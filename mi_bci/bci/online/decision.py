"""Causal decision layers on the p_raw stream (+ per-window quality).

Every layer implements ``update(p, ok, t) -> (p_smooth, state)`` with
``state in {"REST", "CANDIDATE", "GRIP", "UNCERTAIN"}``, uses only past/current inputs, and
exposes ``on_threshold`` / ``off_threshold`` on the p_smooth scale (for plots). Build one from
config with ``build({"type": ..., "params": {...}})``. The FSM ('fsm') is the default.

Bad-quality windows (``ok=False``): with ``bad_quality='uncertain'`` (default) the layer
outputs UNCERTAIN, does not feed the window into its smoother and, when quality returns,
restarts from REST (fresh evidence required). With ``bad_quality='hold'`` the previous state
is held and the window is ignored.
"""
from __future__ import annotations

from collections import deque

import numpy as np

REST, CANDIDATE, GRIP, UNCERTAIN = "REST", "CANDIDATE", "GRIP", "UNCERTAIN"
STATES = (REST, CANDIDATE, GRIP, UNCERTAIN)
_EPS = 1e-6


def _logit(p: float) -> float:
    p = min(max(p, _EPS), 1 - _EPS)
    return float(np.log(p / (1 - p)))


class DecisionLayer:
    defaults: dict = {}

    def __init__(self, params: dict | None = None):
        self.p = {**self.defaults, **(params or {})}
        self.reset()

    def reset(self):
        pass

    on_threshold = property(lambda self: self.p.get("on", 0.5))
    off_threshold = property(lambda self: self.p.get("off", self.p.get("on", 0.5)))


class _Thresholded(DecisionLayer):
    """Smoother + (optionally hysteretic) threshold; subclasses implement ``smooth``."""
    defaults = {"on": 0.5, "off": None, "bad_quality": "uncertain"}

    def reset(self):
        self.state = REST
        self.last_s = float("nan")
        self._reset_smoother()

    def _reset_smoother(self):
        pass

    @property
    def off_threshold(self):
        return self.p["off"] if self.p["off"] is not None else self.p["on"]

    def update(self, p: float, ok: bool = True, t: float = 0.0):
        if not ok:
            if self.p["bad_quality"] == "hold":
                return self.last_s, self.state
            self.state = REST
            self._reset_smoother()
            return float("nan"), UNCERTAIN
        s = self.smooth(float(p))
        self.last_s = s
        if self.state == GRIP:
            self.state = GRIP if s >= self.off_threshold else REST
        else:
            self.state = GRIP if s >= self.on_threshold else REST
        return s, self.state


class RawThreshold(_Thresholded):
    def smooth(self, p):
        return p


class MovingAverage(_Thresholded):
    defaults = {**_Thresholded.defaults, "n": 4}

    def _reset_smoother(self):
        self.buf = deque(maxlen=int(self.p["n"]))

    def smooth(self, p):
        self.buf.append(p)
        return float(np.mean(self.buf))


class EMA(_Thresholded):
    defaults = {**_Thresholded.defaults, "alpha": 0.3}

    def _reset_smoother(self):
        self.s = None

    def smooth(self, p):
        a = self.p["alpha"]
        self.s = p if self.s is None else a * p + (1 - a) * self.s
        return self.s


class MedianFilter(MovingAverage):
    defaults = {**_Thresholded.defaults, "n": 5}

    def smooth(self, p):
        self.buf.append(p)
        return float(np.median(self.buf))


class MajorityVote(MovingAverage):
    """p_smooth = fraction of the last n windows with p >= p_thr; GRIP if > ``on`` (0.5)."""
    defaults = {**_Thresholded.defaults, "n": 5, "p_thr": 0.5, "on": 0.51}

    def smooth(self, p):
        self.buf.append(1.0 if p >= self.p["p_thr"] else 0.0)
        return float(np.mean(self.buf))


class HMMFilter(_Thresholded):
    """2-state (rest, MI) forward filter. Emission from calibrated p: the classifier posterior
    is converted to a likelihood ratio by dividing out its training prior ``prior``.
    p_smooth = filtered P(MI | p_1..p_t)."""
    defaults = {**_Thresholded.defaults, "p_stay_rest": 0.97, "p_stay_mi": 0.95,
                "prior": 0.5, "on": 0.8, "off": 0.5, "init_mi": 0.1}

    def _reset_smoother(self):
        self.post = np.array([1 - self.p["init_mi"], self.p["init_mi"]])

    def _A(self):
        a, b = self.p["p_stay_rest"], self.p["p_stay_mi"]
        return np.array([[a, 1 - a], [1 - b, b]])

    def smooth(self, p):
        p = min(max(p, _EPS), 1 - _EPS)
        pr = self.p["prior"]
        lik = np.array([(1 - p) / (1 - pr), p / pr])
        pred = self.post @ self._A()
        post = pred * lik
        self.post = post / post.sum()
        return float(self.post[1])


class CUSUM(DecisionLayer):
    """Sequential evidence accumulation on log-odds.

    REST: S = clip(S + logit(p) - drift, 0, s_max); GRIP when S >= h.
    GRIP: D = clip(D - logit(p) - drift_off, 0, s_max); REST when D >= h_off.
    p_smooth reports S/h in REST and 1 - D/h_off in GRIP (both clipped to [0, 1]), so the
    on threshold is 1.0 and the off threshold 0.0 on that scale.
    """
    defaults = {"drift": 0.5, "h": 4.0, "drift_off": 0.5, "h_off": 3.0, "s_max": 8.0,
                "bad_quality": "uncertain"}
    on_threshold = property(lambda self: 1.0)
    off_threshold = property(lambda self: 0.0)

    def reset(self):
        self.state, self.S, self.D, self.last_s = REST, 0.0, 0.0, 0.0

    def update(self, p, ok=True, t=0.0):
        if not ok:
            if self.p["bad_quality"] == "hold":
                return self.last_s, self.state
            self.reset()
            return float("nan"), UNCERTAIN
        z = _logit(float(p))
        q = self.p
        if self.state == REST:
            self.S = min(max(self.S + z - q["drift"], 0.0), q["s_max"])
            if self.S >= q["h"]:
                self.state, self.D = GRIP, 0.0
        else:
            self.D = min(max(self.D - z - q["drift_off"], 0.0), q["s_max"])
            if self.D >= q["h_off"]:
                self.state, self.S = REST, 0.0
        s = min(self.S / q["h"], 1.0) if self.state == REST else 1.0 - min(self.D / q["h_off"], 1.0)
        self.last_s = s
        return s, self.state


class HysteresisFSM(DecisionLayer):
    """REST / CANDIDATE / GRIP / UNCERTAIN state machine on an (optionally EMA-smoothed) p.

    REST -> CANDIDATE      when p_s >= on (and not in refractory)
    CANDIDATE -> GRIP      after ``dwell_n`` consecutive windows with p_s >= on
    CANDIDATE -> REST      as soon as p_s < on (evidence must be consecutive)
    GRIP -> REST           when p_s < off for ``off_dwell_n`` consecutive windows AND GRIP has
                           lasted >= ``min_on_s``; then a refractory period of
                           ``refractory_s`` blocks new CANDIDATEs
    any -> UNCERTAIN       on bad quality (abstain); back to REST when quality recovers
                           (``bad_quality='hold'`` instead ignores the window and keeps state)
    """
    defaults = {"alpha": 0.5, "on": 0.65, "off": 0.45, "dwell_n": 3, "off_dwell_n": 2,
                "min_on_s": 1.0, "refractory_s": 1.5, "bad_quality": "uncertain"}

    def reset(self):
        self.state = REST
        self.s = None
        self.n_on = 0
        self.n_off = 0
        self.grip_since = None
        self.refractory_until = -np.inf
        self.last_s = float("nan")

    def update(self, p, ok=True, t=0.0):
        q = self.p
        if not ok:
            if q["bad_quality"] == "hold":
                return self.last_s, self.state
            self.reset()
            return float("nan"), UNCERTAIN
        a = q["alpha"]
        self.s = float(p) if (self.s is None or a >= 1) else a * float(p) + (1 - a) * self.s
        s = self.s
        self.last_s = s
        if self.state in (REST, CANDIDATE):
            if s >= q["on"] and t >= self.refractory_until:
                self.n_on += 1
                self.state = CANDIDATE
                if self.n_on >= q["dwell_n"]:
                    self.state, self.grip_since, self.n_off = GRIP, t, 0
            else:
                self.state, self.n_on = REST, 0
        elif self.state == GRIP:
            self.n_off = self.n_off + 1 if s < q["off"] else 0
            if self.n_off >= q["off_dwell_n"] and t - self.grip_since >= q["min_on_s"] - 1e-9:
                self.state, self.n_on, self.n_off = REST, 0, 0
                self.refractory_until = t + q["refractory_s"]
        return s, self.state


LAYERS = {
    "threshold": RawThreshold, "raw": RawThreshold, "ma": MovingAverage,
    "moving_average": MovingAverage, "ema": EMA, "vote": MajorityVote,
    "majority": MajorityVote, "median": MedianFilter, "fsm": HysteresisFSM,
    "hysteresis": HysteresisFSM, "hmm": HMMFilter, "cusum": CUSUM,
}


def build(cfg: dict | None = None) -> DecisionLayer:
    """cfg: {"type": name, "params": {...}} (defaults to the FSM)."""
    cfg = cfg or {"type": "fsm"}
    return LAYERS[cfg.get("type", "fsm")](cfg.get("params") or {})
