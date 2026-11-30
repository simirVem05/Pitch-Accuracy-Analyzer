"""
Per-beat-segment bass aggregation from a frame-level bass track (research only).

A track has frame times t, confidence conf in [0,1], pitch-class evidence P (frames x 12; one-hot x confidence for
pitch trackers, a normalized distribution for chroma) and pc (argmax or -1). For segment [a, b):

  dur       histogram of frame pitch classes with conf >= thr, normalized          q = voiced share of the segment
  conf      confidence-weighted sum of P, normalized                               q = mean confidence
  onset     as conf, frames in the first half weighted 1, second half 0.35        q = weighted mean confidence
  longest   one-hot on the longest contiguous same-pc run (conf >= thr)            q = run length / segment length
  persist   as conf, after dropping runs shorter than 5 frames (~50 ms)            q = mean confidence of kept frames
  dominant  one-hot argmax of the conf histogram                                   q = dominant share x mean confidence
b is a 12-vector summing to 1 (uniform when nothing is voiced) and q in [0, 1]; q = 0 means "no bass evidence".
"""
from __future__ import annotations

import numpy as np

AGGS = ("dur", "conf", "onset", "longest", "persist", "dominant")


def _runs(pc):
    out, s = [], 0
    for i in range(1, len(pc) + 1):
        if i == len(pc) or pc[i] != pc[s]:
            out.append((s, i, pc[s])); s = i
    return out


def aggregate(track, edges, how="conf", thr=0.3):
    t, conf, P, pc = track["t"], np.asarray(track["conf"], float), np.asarray(track["P"], float), np.asarray(track["pc"]).astype(int)
    n = len(edges) - 1
    B = np.full((n, 12), 1 / 12.0)
    q = np.zeros(n)
    lo = np.searchsorted(t, edges[:-1]); hi = np.searchsorted(t, edges[1:])
    for i in range(n):
        a, b = lo[i], hi[i]
        if b <= a:
            continue
        c, Pi, p = conf[a:b], P[a:b], pc[a:b]
        v = (p >= 0) & (c >= thr)
        if how == "dur":
            h = np.bincount(p[v], minlength=12).astype(float)
            qq = v.mean()
        elif how in ("conf", "onset", "persist"):
            w = np.ones(b - a)
            if how == "onset":
                w[(b - a) // 2:] = 0.35
            if how == "persist":
                keep = np.zeros(b - a, bool)
                for s, e, val in _runs(np.where(v, p, -1)):
                    if val >= 0 and e - s >= 5:
                        keep[s:e] = True
                w = w * keep
            h = (Pi * w[:, None]).sum(0)
            qq = float((c * w).sum() / max(w.sum(), 1e-9)) if w.sum() > 0 else 0.0
            if how == "persist" and not keep.any():
                qq = 0.0
        elif how == "longest":
            best = None
            for s, e, val in _runs(np.where(v, p, -1)):
                if val >= 0 and (best is None or e - s > best[1] - best[0]):
                    best = (s, e, val)
            h = np.zeros(12)
            if best:
                h[best[2]] = 1.0; qq = (best[1] - best[0]) / (b - a)
            else:
                qq = 0.0
        elif how == "dominant":
            hh = (Pi * v[:, None]).sum(0)
            h = np.zeros(12)
            if hh.sum() > 0:
                k = int(np.argmax(hh)); h[k] = 1.0
                qq = float(hh[k] / hh.sum() * c[v].mean())
            else:
                qq = 0.0
        else:
            raise ValueError(how)
        if h.sum() > 0:
            B[i] = h / h.sum(); q[i] = float(np.clip(qq, 0, 1))
    return B, q
