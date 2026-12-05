"""Shared plotting helpers (subagent B). Matplotlib, Agg backend, no state."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from . import io  # noqa: E402
from . import labels as L  # noqa: E402

STATE_COLORS = {L.REST: "#9ecae1", L.MI: "#fc9272", L.TRANS_IN: "#fdd0a2",
                L.TRANS_OUT: "#c7e9c0", L.BASELINE: "#d9d9d9", L.UNKNOWN: "#ffffff"}
CLASS_COLORS = {0: "#3182bd", 1: "#de2d26"}
BLOCK_COLORS = {"A": "#1b9e77", "B": "#d95f02", "C": "#7570b3", "D": "#e7298a"}

# Schematic 2-D positions (top view, nose up, left hemisphere at negative x) for the 8 electrodes
POS = {"FC4": (0.42, 0.38), "FC3": (-0.42, 0.38), "CP3": (-0.42, -0.38), "FCz": (0.0, 0.38),
       "C4": (0.45, 0.0), "Cz": (0.0, 0.0), "C5": (-0.78, 0.0), "C3": (-0.45, 0.0)}


def savefig(fig, path, dpi: int = 110):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def state_bands(ax, state: np.ndarray, fs: float = io.FS, alpha: float = 0.6,
                states=(L.REST, L.MI, L.TRANS_IN, L.TRANS_OUT, L.BASELINE)):
    """Shade contiguous runs of each state code along x (seconds)."""
    d = np.flatnonzero(np.diff(state.astype(int))) + 1
    starts = np.concatenate([[0], d])
    ends = np.concatenate([d, [len(state)]])
    for s, e in zip(starts, ends):
        st = int(state[s])
        if st in states:
            ax.axvspan(s / fs, e / fs, color=STATE_COLORS[st], alpha=alpha, lw=0, zorder=0)


def state_legend(ax, loc="upper right", **kw):
    from matplotlib.patches import Patch
    h = [Patch(color=STATE_COLORS[k], label=L.STATE_NAMES[k]) for k in
         (L.BASELINE, L.REST, L.TRANS_IN, L.MI, L.TRANS_OUT, L.UNKNOWN)]
    h[-1].set_edgecolor("k")
    ax.legend(handles=h, loc=loc, ncol=6, fontsize=7, frameon=True, **kw)


def minmax_decimate(t: np.ndarray, y: np.ndarray, q: int):
    """Envelope-preserving decimation for plotting long traces: returns (t2, lo, hi)."""
    n = (len(y) // q) * q
    yr = y[:n].reshape(-1, q)
    return t[:n:q], yr.min(axis=1), yr.max(axis=1)


def topo8(ax, values: dict | np.ndarray, vmin=None, vmax=None, cmap="RdBu_r", title=None,
          fmt="{:+.2f}", mask: dict | None = None, radius: float = 0.17):
    """Schematic 8-electrode 'topography': coloured discs at schematic positions.
    ``values`` is a dict name->value or an array in CH_NAMES order; NaN -> grey; mask[name]=True
    draws the disc hatched (e.g. excluded / bad channel)."""
    if not isinstance(values, dict):
        values = dict(zip(io.CH_NAMES, np.asarray(values, float)))
    v = np.array([values.get(c, np.nan) for c in io.CH_NAMES], float)
    if vmax is None:
        vmax = np.nanmax(np.abs(v)) if np.isfinite(v).any() else 1.0
        vmax = vmax or 1.0
    if vmin is None:
        vmin = -vmax
    cm = plt.get_cmap(cmap)
    norm = matplotlib.colors.Normalize(vmin, vmax)
    ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=1))
    ax.plot([-0.08, 0, 0.08], [0.99, 1.1, 0.99], "k", lw=1)
    for c, val in zip(io.CH_NAMES, v):
        x, y = POS[c]
        col = "#bbbbbb" if not np.isfinite(val) else cm(norm(val))
        hatch = "///" if (mask or {}).get(c) else None
        ax.add_patch(Circle((x, y), radius, facecolor=col, edgecolor="k", lw=0.6, hatch=hatch))
        ax.text(x, y + 0.04, c, ha="center", va="center", fontsize=7)
        if np.isfinite(val):
            ax.text(x, y - 0.07, fmt.format(val), ha="center", va="center", fontsize=6)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=cm)


def heatmap(ax, M: np.ndarray, rows, cols, vmin=None, vmax=None, cmap="RdBu_r", fmt="{:.2f}",
            annot=None, title=None, fontsize=7):
    """Annotated heatmap. ``annot`` (same shape, strings) overrides the formatted values."""
    M = np.asarray(M, float)
    if vmax is None:
        vmax = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0
    if vmin is None:
        vmin = -vmax
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=fontsize)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=fontsize)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            txt = annot[i][j] if annot is not None else (fmt.format(M[i, j])
                                                          if np.isfinite(M[i, j]) else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=fontsize - 1)
    if title:
        ax.set_title(title, fontsize=9)
    return im
