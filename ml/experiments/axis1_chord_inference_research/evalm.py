"""
Evaluation metrics for chord weights against annotated (or expert-mixture) harmony. Research only.

A "song" record holds per segment: duration, the parsed reference chord, its vocabulary set index (or -1),
the frozen reference compatibility vector (or None), and its family. Metrics are duration-weighted within a
song; songs are the bootstrap unit.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

import common as C
import recog as R

K = C.K


def prepare_refs(labels: Sequence[str]) -> Dict[str, np.ndarray]:
    n = len(labels)
    chord = np.zeros(n, bool)
    kset = np.full(n, -1)
    supported = np.zeros(n, bool)
    root = np.full(n, -1)
    fam = np.empty(n, object)
    Href = np.full((n, 12), np.nan)
    tiers = np.full((n, 12), -1)
    pcs = []
    qual = np.full(n, -1)
    for i, l in enumerate(labels):
        c = C.parse(l)
        fam[i] = C.family(c)
        pcs.append(c.pcs)
        if not c.is_chord:
            continue
        chord[i] = True
        root[i] = c.root
        k = C.vocab_index(c)
        kset[i] = -1 if k is None else k
        v = C.reference_vector(c)
        if v is not None:
            supported[i] = True
            Href[i] = v
            tiers[i] = C.reference_tiers(c)
            qual[i] = R.QUALS.index(C.frozen_quality(c))
    return {"chord": chord, "kset": kset, "supported": supported, "root": root, "family": fam, "Href": Href,
            "tiers": tiers, "pcs": pcs, "qual": qual}


SET_BIN = (C.VOCAB.binary > 0).astype(float)                 # (K, 12)
ROOT_MEMBER = np.zeros((K, 12), bool)
for _k in range(K):
    ROOT_MEMBER[_k, C.ROOTS_OF_SET[_k]] = True
FAMS = ("maj", "min", "dim", "aug", "sus", "power")
FAM_MEMBER = np.array([[f in R.SET_FAMILIES[k] for f in FAMS] for k in range(K)])


def _rank_rows(X):
    from scipy.stats import rankdata
    return rankdata(X, axis=1)


def song_metrics(W: np.ndarray, refs: Dict, dur: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """W (n, K) weights (NaN rows = abstained). Duration-weighted metrics over chord segments (vectorized)."""
    valid = ~np.isnan(W[:, 0])
    cm = refs["chord"] if mask is None else (refs["chord"] & mask)
    base = cm & valid
    out: Dict[str, float] = {}
    tot_chord = float(dur[cm].sum())
    out["coverage"] = float(dur[base].sum() / tot_chord) if tot_chord > 0 else np.nan
    sup = base & refs["supported"]
    out["_sup_dur"] = float(dur[sup].sum())
    out["_base_dur"] = float(dur[base].sum())
    if not base.any():
        return out
    Wz = np.nan_to_num(W)
    top = np.argmax(Wz, 1)
    d = dur
    def wm(x, m):
        return float(np.sum(x[m] * d[m]) / np.sum(d[m])) if m.any() and d[m].sum() > 0 else np.nan
    if "pcbin" not in refs:
        refs["pcbin"] = np.array([[p in s for p in range(12)] for s in refs["pcs"]], float)
        refs["famidx"] = np.array([FAMS.index(f) if f in FAMS else -1 for f in refs["family"]])
    pb = refs["pcbin"]
    inter = (SET_BIN[top] * pb).sum(1)
    union = np.clip(SET_BIN[top] + pb, 0, 1).sum(1)
    out["jaccard"] = wm(inter / np.clip(union, 1, None), base)
    rr = np.clip(refs["root"], 0, 11)
    out["root"] = wm(ROOT_MEMBER[top, rr].astype(float), base)
    fi = refs["famidx"]
    out["family"] = wm(np.where(fi >= 0, FAM_MEMBER[top, np.clip(fi, 0, None)], False).astype(float), base)
    out["exact"] = wm((top == refs["kset"]).astype(float), sup)
    order = np.argsort(-Wz, 1)
    for k in (3, 5):
        out[f"top{k}"] = wm((order[:, :k] == refs["kset"][:, None]).any(1).astype(float), sup)
    idx = np.arange(len(top))
    wref = np.where(refs["kset"] >= 0, Wz[idx, np.clip(refs["kset"], 0, None)], 0.0)
    out["w_ref"] = wm(wref, sup)
    out["nll"] = wm(-np.log(np.clip(wref, 1e-6, None)), sup)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(Wz > 0, Wz * np.log(np.where(Wz > 0, Wz, 1)), 0).sum(1) / np.log(K)
    out["entropy"] = wm(ent, base)
    out["max_w"] = wm(Wz.max(1), base)
    H = C.compat_from_weights(Wz)
    Hr = np.where(np.isnan(refs["Href"]), 0, refs["Href"])
    err = np.abs(H - Hr)
    out["compat_mae"] = wm(err.mean(1), sup)
    out["compat_mse"] = wm((err ** 2).mean(1), sup)
    out["compat_max"] = wm(err.max(1), sup)
    out["severe_err_share"] = wm((err >= 0.5).mean(1), sup)
    T = refs["tiers"]
    for t, name in enumerate(("chord_tone", "extension", "tension", "clash")):
        m = T == t
        cnt = m.sum(1)
        row = np.where(cnt > 0, (err * m).sum(1) / np.clip(cnt, 1, None), np.nan)
        out[f"compat_mae_{name}"] = wm(np.nan_to_num(row), sup & (cnt > 0))
    c0 = (T == 0).sum(1)
    out["penalized_chord_tones"] = wm(np.where(c0 > 0, ((T == 0) & (H < 0.5)).sum(1) / np.clip(c0, 1, None), 0), sup & (c0 > 0))
    c3 = (T == 3).sum(1)
    out["rewarded_clashes"] = wm(np.where(c3 > 0, ((T == 3) & (H > 0.5)).sum(1) / np.clip(c3, 1, None), 0), sup & (c3 > 0))
    m = sup & (H.std(1) > 0)
    if m.any():
        rh, rr2 = _rank_rows(H[m]), _rank_rows(Hr[m])
        rh -= rh.mean(1, keepdims=True); rr2 -= rr2.mean(1, keepdims=True)
        sp = np.full(len(top), np.nan)
        sp[m] = (rh * rr2).sum(1) / np.sqrt((rh ** 2).sum(1) * (rr2 ** 2).sum(1))
        out["spearman"] = wm(np.nan_to_num(sp), m)
    return out


def segment_records(W: np.ndarray, refs: Dict, dur: np.ndarray, extra: Optional[Dict[str, np.ndarray]] = None):
    """Per-segment rows for calibration / evidence analysis (supported references only)."""
    valid = ~np.isnan(W[:, 0]) & refs["supported"]
    Wz = np.nan_to_num(W)
    top = np.argmax(Wz, 1)
    rows = {"dur": dur[valid], "correct": (top == refs["kset"])[valid], "max_w": Wz.max(1)[valid],
            "w_ref": Wz[np.arange(len(top)), np.clip(refs["kset"], 0, None)][valid] * (refs["kset"][valid] >= 0),
            "compat_mae": np.nanmean(np.abs(C.compat_from_weights(Wz) - refs["Href"]), 1)[valid]}
    for k, v in (extra or {}).items():
        rows[k] = np.asarray(v)[valid]
    return rows


AGG_KEYS = ("compat_mae", "compat_mse", "severe_err_share", "exact", "root", "family", "jaccard", "top3", "top5", "w_ref", "nll", "entropy", "max_w",
            "compat_max", "compat_mae_chord_tone", "compat_mae_extension", "compat_mae_tension", "compat_mae_clash",
            "penalized_chord_tones", "rewarded_clashes", "spearman", "coverage")


def aggregate(per_song: List[Dict[str, float]], seed: int = 20261129, n_boot: int = 2000) -> Dict[str, Dict[str, float]]:
    """Duration-weighted mean over songs (weights = supported duration) with song-cluster bootstrap CI."""
    rng = np.random.default_rng(seed)
    w = np.array([s.get("_sup_dur", 0.0) for s in per_song])
    out = {}
    idx = rng.integers(0, len(per_song), size=(n_boot, len(per_song)))
    for k in AGG_KEYS:
        x = np.array([s.get(k, np.nan) for s in per_song], float)
        ok = ~np.isnan(x) & (w > 0)
        if not ok.any():
            continue
        mean = float(np.sum(x[ok] * w[ok]) / np.sum(w[ok]))
        xb, wb = np.where(ok, x, 0)[idx], np.where(ok, w, 0)[idx]
        bs = (xb * wb).sum(1) / np.clip(wb.sum(1), 1e-12, None)
        out[k] = {"mean": mean, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_songs": int(ok.sum())}
    return out


def paired(per_a: List[Dict], per_b: List[Dict], key: str = "compat_mae", seed: int = 20261129, n_boot: int = 2000) -> Dict[str, float]:
    """b - a per song (weights = a's supported duration), song-cluster bootstrap."""
    rng = np.random.default_rng(seed)
    a = np.array([s.get(key, np.nan) for s in per_a], float)
    b = np.array([s.get(key, np.nan) for s in per_b], float)
    w = np.array([s.get("_sup_dur", 0.0) for s in per_a])
    ok = ~np.isnan(a) & ~np.isnan(b) & (w > 0)
    a, b, w = a[ok], b[ok], w[ok]
    if not ok.any():
        return {}
    d = b - a
    mean = float(np.sum(d * w) / w.sum())
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = (d[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return {"diff": mean, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_songs": int(ok.sum()),
            "songs_better": int(np.sum(d < 0)), "songs_worse": int(np.sum(d > 0))}


def calibration(rows: Dict[str, np.ndarray], bins: int = 10) -> Dict[str, object]:
    mw, cor, dur = rows["max_w"], rows["correct"].astype(float), rows["dur"]
    edges = np.linspace(0, 1, bins + 1)
    table, ece, tot = [], 0.0, dur.sum()
    for a, b in zip(edges[:-1], edges[1:]):
        m = (mw >= a) & (mw < b if b < 1 else mw <= b)
        if not m.any():
            continue
        conf, acc, share = float(np.average(mw[m], weights=dur[m])), float(np.average(cor[m], weights=dur[m])), float(dur[m].sum() / tot)
        table.append({"bin": [float(a), float(b)], "mean_max_weight": conf, "accuracy": acc, "time_share": share})
        ece += share * abs(conf - acc)
    return {"ece": float(ece), "bins": table}


def auroc(score: np.ndarray, label: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    """Weighted AUROC of score for binary label (rank-based)."""
    w = np.ones_like(score) if w is None else w
    order = np.argsort(score)
    s, l, ww = score[order], label[order].astype(bool), w[order]
    pos, neg = ww[l].sum(), ww[~l].sum()
    if pos == 0 or neg == 0:
        return float("nan")
    cum_neg = np.cumsum(np.where(~l, ww, 0))
    # ties: average
    auc = np.sum(ww[l] * (cum_neg[l] - 0.5 * np.where(~l, ww, 0)[l])) / (pos * neg)
    return float(auc)
