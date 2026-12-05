"""Incremental uniform-grid reconstruction (streaming twin of bci.io).

``StreamingGridder`` reproduces, chunk by chunk, exactly what
``io.detect_glitch_rows`` -> ``io.grid_indices`` -> ``io.reconstruct`` compute on a whole file:

* grid index: sequential wall-clock-anchored step rule (purely causal, computed on arrival);
* glitch rows: |x| > GLITCH_ABS_UV, or Hampel deviation from the 5-row median (rows i-2..i+2,
  edge-padded) on >= GLITCH_MIN_CH channels; single-channel spikes: deviation > SPIKE_UV on a
  channel of a non-glitch row (io.detect_channel_spikes), repaired on that channel only.  Row i is therefore only *confirmed* once row i+2
  has arrived  -> fixed lookahead of ``LOOKAHEAD_ROWS = 2`` rows (8 ms nominal);
* missing grid points / glitch rows are linearly interpolated between the neighbouring good
  rows (per channel, skipping that channel's spikes), so samples inside a gap are emitted when
  the next good row is confirmed (one more row after a single-channel spike);
* a per-sample ``glitch`` flag marks grid samples from glitch rows or rows with any spike;
* runs of > max_interp missing samples are flagged invalid.

At end of stream call ``finalize()``: the last two rows are confirmed with edge padding (as io
does) and trailing grid points after the last good row are emitted (held at the last good value).

Emitted samples are strictly in grid order, each exactly once.
"""
from __future__ import annotations

import numpy as np

from .. import io

LOOKAHEAD_ROWS = 2


class StreamingGridder:
    def __init__(self, n_ch: int = io.N_CH, period: float = 1.0 / io.FS, tol: float = 1.5,
                 max_interp: int = io.MAX_INTERP, abs_uv: float = io.GLITCH_ABS_UV,
                 dev_uv: float = io.GLITCH_DEV_UV, min_ch: int = io.GLITCH_MIN_CH,
                 spike_uv: float = io.SPIKE_UV):
        self.spike_uv = spike_uv
        self.n_ch, self.period, self.tol = n_ch, period, tol
        self.max_interp, self.abs_uv, self.dev_uv, self.min_ch = max_interp, abs_uv, dev_uv, min_ch
        self.ts0: float | None = None
        self._prev_ts: float | None = None
        self._prev_k = 0
        self.n_rows = 0                    # rows received
        self.n_confirmed = 0               # rows whose glitch status is decided
        # pending rows (not yet confirmed) plus up to 2 confirmed rows of context
        self._ctx_v = np.empty((0, n_ch))  # rows [n_confirmed - n_ctx, n_rows)
        self._ctx_k = np.empty(0, np.int64)
        self._n_ctx = 0                    # number of leading context rows in _ctx_*
        # confirmed rows whose grid index has not been emitted yet
        self._rk = np.empty(0, np.int64)
        self._rv = np.empty((0, n_ch))
        self._rgood = np.empty(0, bool)
        self._rspk = np.empty((0, n_ch), bool)
        self._anchor: list = [None] * n_ch  # per channel: last (k, value) already emitted
        self._prev_good_k = -1             # last whole-row-good grid index already emitted
        self._k_last = -1                  # grid index of the last row received
        self.next_grid = 0                 # next grid index to emit
        self.finalized = False
        self.stats = {"rows": 0, "glitch_rows": 0, "channel_spikes": 0, "interp_samples": 0,
                      "invalid_samples": 0}

    # ------------------------------------------------------------------ grid index (causal)
    def _grid_index(self, ts: np.ndarray) -> np.ndarray:
        k = np.empty(len(ts), np.int64)
        start = 0
        if self.ts0 is None:
            self.ts0 = float(ts[0])
            self._prev_ts = ts[0]
            self._prev_k = 0
            k[0] = 0
            start = 1
        prev, pts = self._prev_k, self._prev_ts
        per, tol, ts0 = self.period, self.tol, self.ts0
        for i in range(start, len(ts)):
            t = ts[i]
            step = max(1, int(round((t - pts) / per)))
            cand = prev + step
            rel = (t - ts0) / per
            err = cand - rel
            if err > tol or err < -tol:
                cand = max(prev + 1, int(round(rel)))
            k[i] = cand
            prev, pts = cand, t
        self._prev_k, self._prev_ts = prev, pts
        return k

    # ------------------------------------------------------------------ public API
    def push(self, samples: np.ndarray, timestamps: np.ndarray):
        """samples (n_ch, m) raw µV, timestamps (m,) unix s.
        Returns (x (n_ch, j), valid (j,), interp (j,), glitch (j,), first_grid_index)."""
        if self.finalized:
            raise RuntimeError("gridder already finalized")
        ts = np.asarray(timestamps, np.float64)
        v = np.asarray(samples, np.float64).T             # (m, n_ch)
        if len(ts) == 0:
            return self._empty()
        k = self._grid_index(ts)
        self._k_last = int(k[-1])
        self._ctx_v = np.concatenate([self._ctx_v, v])
        self._ctx_k = np.concatenate([self._ctx_k, k])
        self.n_rows += len(ts)
        self.stats["rows"] = self.n_rows
        # Hampel/spike checks are only applied by io when the file has >= 5 rows.
        if self.n_rows < 5:
            return self._empty()
        self._confirm(self.n_rows - LOOKAHEAD_ROWS, final=False)
        return self._emit(final=False)

    def finalize(self):
        """Flush at end of stream (edge padding and trailing hold as in io)."""
        if self.finalized:
            return self._empty()
        self._confirm(self.n_rows, final=True)
        self.finalized = True
        return self._emit(final=True)

    @property
    def latency_rows(self) -> int:
        return LOOKAHEAD_ROWS

    # ------------------------------------------------------------------ internals
    def _empty(self):
        return (np.empty((self.n_ch, 0)), np.empty(0, bool), np.empty(0, bool),
                np.empty(0, bool), self.next_grid)

    def _confirm(self, upto: int, final: bool):
        """Decide glitch rows / channel spikes for rows [n_confirmed, upto)."""
        n_new = upto - self.n_confirmed
        if n_new <= 0:
            return
        V, K, c = self._ctx_v, self._ctx_k, self._n_ctx
        rows = V[c:c + n_new]
        bad = (np.abs(rows) > self.abs_uv).any(axis=1)
        spk = np.zeros(rows.shape, bool)
        if self.n_rows >= 5:
            # 5-row neighbourhood with edge padding at the global start / end
            left = V[:c]
            if c < 2:
                left = np.concatenate([np.repeat(V[:1], 2 - c, axis=0), left])
            right = V[c + n_new:c + n_new + 2]
            need = 2 - len(right)
            if need > 0:
                if not final:
                    raise AssertionError("lookahead not available")
                right = np.concatenate([right, np.repeat(V[-1:], need, axis=0)])
            pad = np.concatenate([left, rows, right])
            stack = np.stack([pad[i:i + n_new] for i in range(5)], axis=0)
            dev = np.abs(rows - np.median(stack, axis=0))
            bad |= (dev > self.dev_uv).sum(axis=1) >= self.min_ch
            spk = dev > self.spike_uv
            spk[bad] = False
        self.stats["glitch_rows"] += int(bad.sum())
        self.stats["channel_spikes"] += int(spk.sum())
        self._rk = np.concatenate([self._rk, K[c:c + n_new]])
        self._rv = np.concatenate([self._rv, rows])
        self._rgood = np.concatenate([self._rgood, ~bad])
        self._rspk = np.concatenate([self._rspk, spk])
        self.n_confirmed = upto
        keep_from = max(0, c + n_new - 2)                 # keep 2 confirmed rows of context
        self._ctx_v = V[keep_from:]
        self._ctx_k = K[keep_from:]
        self._n_ctx = c + n_new - keep_from

    def _emit(self, final: bool):
        """Emit grid points whose value is fully determined. Channel c is interpolated between
        rows that are whole-row good AND not a spike on c (as io.reconstruct), so the grid can
        only be emitted up to the earliest channel's latest anchor (normally the last confirmed
        row; one more good row later when that row has a single-channel spike)."""
        K, Vv, good, spk = self._rk, self._rv, self._rgood, self._rspk
        g0 = self.next_grid
        anch = good[:, None] & ~spk                       # (r, n_ch)
        if final:
            g1 = self._k_last
        else:
            if not anch.any(axis=0).all():
                return self._empty()
            g1 = int(min(K[np.where(anch[:, c])[0][-1]] for c in range(self.n_ch)))
        if g1 < g0:
            return self._empty()
        grid = np.arange(g0, g1 + 1)
        x = np.empty((self.n_ch, len(grid)))
        for c in range(self.n_ch):
            sel = anch[:, c]
            xp, fp = K[sel], Vv[sel, c]
            if self._anchor[c] is not None:
                xp = np.concatenate([[self._anchor[c][0]], xp])
                fp = np.concatenate([[self._anchor[c][1]], fp])
            if len(xp) == 0:
                raise RuntimeError(f"no good samples on channel {c}")
            x[c] = np.interp(grid, xp, fp)
            le = sel & (K <= g1)
            if le.any():
                j = np.where(le)[0][-1]
                self._anchor[c] = (int(K[j]), float(Vv[j, c]))
        done = K <= g1
        kg = K[done & good]
        interp = np.ones(len(grid), bool)
        interp[kg - g0] = False
        valid = np.ones(len(grid), bool)
        allk = np.concatenate([[self._prev_good_k], kg])
        if final:
            allk = np.concatenate([allk, [g1 + 1]])      # trailing run after last good row
        gaps = np.diff(allk) - 1
        for j in np.where(gaps > self.max_interp)[0]:
            a, b = allk[j] + 1, allk[j + 1]               # missing indices [a, b)
            valid[a - g0:b - g0] = False
        glitch = np.zeros(len(grid), bool)
        glitch[K[done & (~good | spk.any(axis=1))] - g0] = True
        if len(kg):
            self._prev_good_k = int(kg[-1])
        keep = ~done
        self._rk, self._rv, self._rgood, self._rspk = K[keep], Vv[keep], good[keep], spk[keep]
        self.next_grid = g1 + 1
        self.stats["interp_samples"] += int(interp.sum())
        self.stats["invalid_samples"] += int((~valid).sum())
        return x, valid, interp, glitch, g0
