"""Sample sources for the online decoder (SPEC.md, Online contract).

``Source.read() -> (samples (8, k) float64 µV, timestamps (k,) unix s) | None`` (None = end).
Sources deliver RAW rows only; they never expose labels.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Protocol, runtime_checkable

import numpy as np

from .. import io


@runtime_checkable
class Source(Protocol):
    def read(self) -> tuple[np.ndarray, np.ndarray] | None: ...


class ArraySource:
    """Stream given raw arrays (v (m, 8) or (8, m) via ``channels_first``) in fixed or random
    chunks. For tests."""

    def __init__(self, timestamps: np.ndarray, values: np.ndarray, chunk: int | str = 1,
                 seed: int = 42, channels_first: bool = False):
        self.ts = np.asarray(timestamps, np.float64)
        v = np.asarray(values, np.float64)
        self.v = v if channels_first else v.T                  # (8, m)
        self.chunk, self.rng, self.i = chunk, np.random.default_rng(seed), 0

    def _next_size(self) -> int:
        if self.chunk == "realistic":
            return int(self.rng.integers(1, 17))
        return int(self.chunk)

    def read(self):
        if self.i >= len(self.ts):
            return None
        k = self._next_size()
        a, b = self.i, min(self.i + k, len(self.ts))
        self.i = b
        return self.v[:, a:b].copy(), self.ts[a:b].copy()


class CsvReplaySource(ArraySource):
    """Replay a recording's RAW CSV rows in chronological (file) order.

    chunk: 'realistic' (random 1-16 rows per read, mimicking WebSocket/SPI batching),
           'timestamp' (all rows whose Pi timestamp falls into the same ``batch_s`` slot), or an
           int (fixed rows per read).
    realtime: sleep so that chunks are delivered at wall-clock pace (``speed`` x real time).
    No labels are loaded or exposed.
    """

    def __init__(self, rec_id: str, chunk: int | str = "realistic", realtime: bool = False,
                 seed: int = 42, speed: float = 1.0, batch_s: float = 0.02):
        ts, v = io.read_raw_csv(io.raw_path(rec_id))
        super().__init__(ts, v, chunk if chunk != "timestamp" else 1, seed)
        self.mode_ts = chunk == "timestamp"
        self.batch_s, self.realtime, self.speed = batch_s, realtime, speed
        self.rec_id = rec_id
        self._t_start: float | None = None

    @property
    def t0_unix(self) -> float:
        return float(self.ts[0])

    def read(self):
        if self.i >= len(self.ts):
            return None
        if self.mode_ts:
            slot_end = self.ts[self.i] - (self.ts[self.i] - self.ts[0]) % self.batch_s \
                + self.batch_s
            b = int(np.searchsorted(self.ts, slot_end, side="left"))
            b = max(b, self.i + 1)
            a, self.i = self.i, b
            out = self.v[:, a:b].copy(), self.ts[a:b].copy()
        else:
            out = super().read()
        if self.realtime:
            if self._t_start is None:
                self._t_start = time.monotonic()
            due = (out[1][-1] - self.ts[0]) / self.speed
            lag = due - (time.monotonic() - self._t_start)
            if lag > 0:
                time.sleep(lag)
        return out


_EOF = ("EOF",)
LSB_UV_GAIN1 = 2 * 4.5e6 / (1 << 24)          # 0.536441802978515625 µV/code (dataset.yaml)
GAIN_FROM_BITS = {0: 1, 1: 2, 2: 4, 3: 6, 4: 8, 5: 12, 6: 24}
CHSET_REGS = [0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C]


class LiveSource:
    """pieeg-server WebSocket client (mirrors pieeg-mi-recorder/mirecorder/eeg_client.py).

    * Runs an asyncio client in a background thread; ``read()`` is synchronous and returns
      ``(samples (8, k) µV, timestamps (k,) Pi unix s)``, an EMPTY chunk when nothing arrived
      within ``timeout`` s, or ``None`` only after ``close()`` (or, for the fake server with
      ``stop_on_end=True``, after its end-of-replay message).
    * Units: pieeg-server sends µV (``code * LSB / gain`` rounded to 0.001). ``units='counts'``
      multiplies by the per-channel µV/code instead (for a server that sends codes).
    * Refuses non-raw streams: if the welcome frame reports ``filter`` or ``notch_filter`` true,
      or if < 99 % of the last 250 samples are exact multiples of the ADC LSB (server filter
      switched on mid-run, which the server does not announce), samples are DROPPED and
      ``status['state']`` becomes ``'refused_filtered'``. The decoder then sees no data and the
      runner reports UNCERTAIN; nothing crashes.
    * Reconnects with exponential backoff (0.5 -> 3 s). Each connection is a new ``session``;
      a chunk returned by ``read()`` never spans two sessions, and ``self.chunk_session`` tells
      the caller which one it belongs to, so it can restart the Decoder (grid / filter state are
      not continuous across a gap of unknown length).
    * ``clock``: optional object with ``to_local(t_pi) -> float | None`` (e.g. the recorder's
      ``OnlineOffsetEstimator`` fed by pi_clock_server). Timestamps passed to the decoder stay
      on the Pi clock (as in the CSVs); the clock model is only used for the sample-age display.
      Without it, age is measured from frame arrival.
    Software only: nothing is written to the device except the read-only ``reg_read`` command.
    """

    def __init__(self, url: str = "ws://neuralrelay.local:1616", timeout: float = 0.05,
                 units: str = "uv", refuse_filtered: bool = True, clock=None,
                 stop_on_end: bool = False, reconnect: bool = True, max_chunk: int = 512):
        import queue
        self.url, self.timeout, self.units = url, timeout, units
        self.refuse_filtered, self.clock = refuse_filtered, clock
        self.stop_on_end, self.reconnect, self.max_chunk = stop_on_end, reconnect, max_chunk
        self.q: queue.Queue = queue.Queue()
        self.scales = np.full(io.N_CH, LSB_UV_GAIN1)
        self.session = 0
        self.chunk_session = 0
        self._pending = None
        self._thread = None
        self._loop = None
        self._stop = False
        self._ended = False
        self._eof = False
        from collections import deque
        self._raw_recent = deque(maxlen=250)
        self.status = {"state": "idle", "welcome": None, "last_error": None, "received": 0,
                       "dropped_non_raw": 0, "counter_gaps": 0, "counter_resets": 0,
                       "disconnects": 0, "last_arrival": None, "last_t_pi": None,
                       "refused": None, "gains": [1] * io.N_CH}

    # ------------------------------------------------------------------ thread / asyncio
    def start(self) -> "LiveSource":
        if self._thread is None:
            self._thread = threading.Thread(target=self._thread_main, daemon=True,
                                            name="live-source")
            self._thread.start()
        return self

    def _thread_main(self):
        self._loop = asyncio.new_event_loop()
        try:
            self._loop.run_until_complete(self._run())
        except Exception as e:  # pragma: no cover - defensive
            self.status["last_error"] = f"{type(e).__name__}: {e}"
        finally:
            self._loop.close()

    async def _run(self):
        from websockets.asyncio.client import connect
        backoff = 0.5
        while not self._stop:
            self.status["state"] = "connecting"
            try:
                async with connect(self.url, max_size=2 ** 22, open_timeout=5, ping_interval=10,
                                   ping_timeout=10, close_timeout=2) as ws:
                    self._ws = ws
                    backoff = 0.5
                    self.session += 1
                    self._raw_recent.clear()
                    self.status["refused"] = None
                    self._last_n = None
                    await ws.send(json.dumps({"cmd": "reg_read"}))
                    async for raw in ws:
                        if self._stop:
                            break
                        self._handle(json.loads(raw))
                        if self._ended:
                            break
            except Exception as e:
                self.status["last_error"] = f"{type(e).__name__}: {e}"
            if self._stop or self._ended or not self.reconnect:
                break
            self.status["disconnects"] += 1
            self.status["state"] = "disconnected"
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 3.0)
        self.status["state"] = "ended" if self._ended else "closed"
        self.q.put(_EOF)

    def _handle(self, msg: dict):
        if "t" in msg and "n" in msg and isinstance(msg.get("channels"), list):
            self._frame(msg)
        elif msg.get("status") == "connected":
            self.status["welcome"] = msg
            self.status["state"] = "connected"
            if int(msg.get("channels", io.N_CH)) != io.N_CH:
                self.status["last_error"] = f"server reports {msg.get('channels')} channels"
            if self.refuse_filtered and (msg.get("filter") or msg.get("notch_filter")):
                self._refuse("server reports filter/notch ON (stream is not raw)")
        elif msg.get("status") == "end_of_replay" and self.stop_on_end:
            self._ended = True
        elif "reg_config" in msg:
            regs = {int(k, 16): int(v, 16) for k, v in (msg["reg_config"].get("regs") or {}).items()}
            gains = [GAIN_FROM_BITS.get((regs.get(r, 0) >> 4) & 0x7, 24) for r in CHSET_REGS]
            self.status["gains"] = gains
            self.scales = LSB_UV_GAIN1 / np.asarray(gains, float)

    def _refuse(self, why: str):
        self.status["refused"] = why
        self.status["state"] = "refused_filtered"

    def _frame(self, msg: dict):
        now = time.time()
        st = self.status
        st["received"] += 1
        n = int(msg["n"])
        if self._last_n is not None:
            if n <= self._last_n:
                st["counter_resets"] += 1
            elif n > self._last_n + 1:
                st["counter_gaps"] += 1
        self._last_n = n
        vals = np.asarray(msg["channels"][: io.N_CH], float)
        if self.units == "counts":
            vals = vals * self.scales
        c = vals / self.scales
        raw_ok = bool(np.all(np.abs(c - np.round(c)) <= 0.0006 / self.scales + 1e-6))
        self._raw_recent.append(raw_ok)
        if (self.refuse_filtered and len(self._raw_recent) >= 50
                and np.mean(self._raw_recent) < 0.99 and st["refused"] is None):
            self._refuse("samples are not exact ADC-LSB multiples (server-side processing?)")
        st["last_arrival"], st["last_t_pi"] = now, float(msg["t"])
        if st["refused"] is not None:
            st["dropped_non_raw"] += 1
            return
        st["state"] = "streaming"
        self.q.put((self.session, float(msg["t"]), vals))

    # ------------------------------------------------------------------ Source API
    def read(self):
        import queue
        self.start()
        if self._eof:
            return None
        items = []
        first = self._pending
        self._pending = None
        try:
            if first is None:
                first = self.q.get(timeout=self.timeout)
        except queue.Empty:
            return np.empty((io.N_CH, 0)), np.empty(0)
        if first is _EOF:
            self._eof = True
            return None
        sess = first[0]
        items.append(first)
        while len(items) < self.max_chunk:
            try:
                it = self.q.get_nowait()
            except queue.Empty:
                break
            if it is _EOF or it[0] != sess:
                self._pending = it           # keep for the next read (session boundary / end)
                break
            items.append(it)
        self.chunk_session = sess
        ts = np.array([i[1] for i in items])
        v = np.stack([i[2] for i in items], axis=1)
        return v, ts

    def sample_age_s(self) -> float | None:
        """Age of the newest sample: via the Pi clock model if given, else since arrival."""
        st = self.status
        if st["last_t_pi"] is None:
            return None
        if self.clock is not None:
            loc = self.clock.to_local(st["last_t_pi"])
            if loc is not None:
                return time.time() - loc
        return time.time() - st["last_arrival"]

    def close(self):
        self._stop = True
        if self._loop is not None and getattr(self, "_ws", None) is not None:
            try:
                asyncio.run_coroutine_threadsafe(self._ws.close(), self._loop)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5)
