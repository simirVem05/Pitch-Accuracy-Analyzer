"""
Shared experiment harness: recording loaders (BS suite, P2, Billboard), bass evidence per segment, metrics on
interpretation weights, dev grid search with three operating points. Research only; no vocal input anywhere.
"""
from __future__ import annotations

import itertools
import json
import pickle
import warnings
from typing import Dict, List, Optional

import numpy as np

import bassagg as BA
import bassinf as BI
import cb

C, AX = cb.C, cb.AX
import evalm as E  # noqa: E402  (previous investigation, read-only)

# numpy + Apple Accelerate raise spurious floating-point warnings inside matmul on this machine (values are finite;
# checked); silence only those
warnings.filterwarnings("ignore", message=".*encountered in matmul")
FEAT = cb.ARCHIVE / "features"
EXTR = cb.ARCHIVE / "extraction"


# ------------------------------------------------------------------ loaders

def _refs(labels, V):
    refs = E.prepare_refs(labels)
    refs["chord"] &= V.sum(1) > 0
    ri = np.where(refs["supported"], refs["qual"] * 12 + np.clip(refs["root"], 0, 11), -1)
    refs["interp"] = ri
    bass = np.full(len(labels), -1)
    for i, l in enumerate(labels):
        c = C.parse(l)
        if c.is_chord and c.bass is not None:
            bass[i] = c.bass
    refs["ann_bass"] = bass
    refs["inverted"] = refs["chord"] & (bass >= 0) & (bass != refs["root"])
    return refs


def load_audio(source: str, split: str, cond: str = "demucs", extractors=("pyin",)) -> List[Dict]:
    recs = []
    for f in sorted((FEAT / source).glob(f"*__{cond}.pkl")):
        r = pickle.load(open(f, "rb"))
        if r["split"] != split:
            continue
        r["refs"] = _refs(r["labels"], r["V"])
        r["tracks"] = {}
        cf = EXTR / source / f"{r['id']}__{cond}.pkl"
        if cf.exists():
            tr = pickle.load(open(cf, "rb"))
            for x in extractors:
                if x in tr["tracks"]:
                    t = dict(tr["tracks"][x])
                    if abs(tr["tuning"] - r["tuning_semitones"]) > 1e-6 and np.isfinite(t["f0"]).any():
                        import bass_extract as BX      # recompute pitch classes on the production (shared) tuning
                        pc, _ = BX.pc_from_f0(t["f0"].astype(float), r["tuning_semitones"])
                        t["pc"] = pc; t["P"] = BX.onehot(pc, t["conf"].astype(float))
                    r["tracks"][x] = t
        r["bass_cache"] = {}
        recs.append(r)
    return recs


def load_billboard(split: str) -> List[Dict]:
    import sys
    sys.path.insert(0, str(cb.PREV))
    import billboard_experiments as BE
    out = []
    for s in BE.load_split(split):
        labels = None
        z = np.load(C.ARCHIVE / "billboard" / f"{s['id']:04d}.npz")
        labels = list(z["ref"])
        r = {"id": s["id"], "source": "billboard", "cond": "nnls", "split": split, "group": s["group"], "V": s["V"].astype(float),
             "dur": s["dur"], "Ic": None, "labels": labels, "purity": s["purity"], "B_raw": s["B"].astype(float), "bass_cache": {}}
        r["refs"] = _refs(labels, r["V"])
        out.append(r)
    return out


# ------------------------------------------------------------------ bass evidence

def bass_evidence(r: Dict, bcfg: Dict):
    """-> (b (n,12), q (n,)) for a bass configuration {extractor, agg, thr, q_mode}."""
    key = tuple(sorted(bcfg.items()))
    if key in r["bass_cache"]:
        return r["bass_cache"][key]
    if r["source"] == "billboard":
        B = r["B_raw"]
        s = B.sum(1)
        b = np.where(s[:, None] > 0, B / np.clip(s[:, None], 1e-12, None), 1 / 12)
        qm = bcfg.get("q_mode", "conc")
        if qm == "conc":
            q = np.clip((b.max(1) - 1 / 12) / (11 / 12), 0, 1)
        elif qm == "energy":
            med = np.median(s[s > 0]) if (s > 0).any() else 1.0
            q = np.clip(s / med, 0, 1)
        else:
            q = (s > 0).astype(float)
        if bcfg.get("sharpen", 1.0) != 1.0:
            b = b ** bcfg["sharpen"]; b /= b.sum(1, keepdims=True)
    else:
        tr = r["tracks"].get(bcfg["extractor"])
        if tr is None:
            raise KeyError(f"{r['id']}: no track {bcfg['extractor']}")
        b, q = BA.aggregate(tr, r["edges"], bcfg.get("agg", "conf"), bcfg.get("thr", 0.3))
        qm = bcfg.get("q_mode", "agg")
        if qm == "one":
            q = (q > 0).astype(float)
        elif qm == "sqrt":
            q = np.sqrt(q)
    r["bass_cache"][key] = (b, q)
    return b, q


# ------------------------------------------------------------------ inference wrapper

def run(r: Dict, cfg: Dict, fit: Dict) -> Dict[str, np.ndarray]:
    if cfg.get("method") == "production":
        if r["source"] == "billboard":
            out = BI.production(r["V"])
        else:
            W = r["prod_W"]
            out = BI.production(r["V"])
            assert np.allclose(np.nan_to_num(out["Ws"]), np.nan_to_num(W))
        return out
    b = q = None
    if cfg.get("beta"):
        b, q = bass_evidence(r, cfg["bass"])
    return BI.infer(r["V"], cfg, fit, b, q, r.get("Ic"))


# ------------------------------------------------------------------ metrics

def metrics(out: Dict, r: Dict, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    refs, dur = r["refs"], r["dur"]
    Ws, H, Wi = out["Ws"], out["H"], out["Wi"]
    m = E.song_metrics(Ws, refs, dur, mask)          # recognition metrics on set weights (compat recomputed below)
    valid = ~np.isnan(Ws[:, 0])
    cm = refs["chord"] if mask is None else (refs["chord"] & mask)
    sup = cm & valid & refs["supported"]
    if not sup.any():
        return m
    d = dur

    def wm(x, mm):
        return float(np.sum(x[mm] * d[mm]) / np.sum(d[mm])) if mm.any() and d[mm].sum() > 0 else np.nan

    Hz = np.nan_to_num(H)
    Hr = np.where(np.isnan(refs["Href"]), 0, refs["Href"])
    err = np.abs(Hz - Hr)
    m["compat_mae"] = wm(err.mean(1), sup)
    m["compat_mse"] = wm((err ** 2).mean(1), sup)
    m["compat_max"] = wm(err.max(1), sup)
    m["severe_err_share"] = wm((err >= 0.5).mean(1), sup)
    T = refs["tiers"]
    for t, name in enumerate(("chord_tone", "extension", "tension", "clash")):
        mm = T == t
        cnt = mm.sum(1)
        row = np.where(cnt > 0, (err * mm).sum(1) / np.clip(cnt, 1, None), np.nan)
        m[f"compat_mae_{name}"] = wm(np.nan_to_num(row), sup & (cnt > 0))
    c0 = (T == 0).sum(1)
    m["penalized_chord_tones"] = wm(np.where(c0 > 0, ((T == 0) & (Hz < 0.5)).sum(1) / np.clip(c0, 1, None), 0), sup & (c0 > 0))
    c3 = (T == 3).sum(1)
    m["rewarded_clashes"] = wm(np.where(c3 > 0, ((T == 3) & (Hz > 0.5)).sum(1) / np.clip(c3, 1, None), 0), sup & (c3 > 0))
    Wiz = np.nan_to_num(Wi)
    ti = Wiz.argmax(1)
    ri = refs["interp"]
    m["root_interp"] = wm((BI.ROOT[ti] == refs["root"]).astype(float), sup)
    m["exact_interp"] = wm((ti == ri).astype(float), sup)
    wri = Wiz[np.arange(len(ti)), np.clip(ri, 0, None)]
    m["nll_interp"] = wm(-np.log(np.clip(wri, 1e-6, None)), sup)
    # root-marginal: total weight on interpretations with the reference root
    rootw = (Wiz * (BI.ROOT[None, :] == refs["root"][:, None])).sum(1)
    m["root_weight"] = wm(rootw, sup)
    m["_n_sup"] = int(sup.sum())
    return m


KEYS = ("compat_mae", "compat_mse", "nll", "nll_interp", "exact", "root", "root_interp", "root_weight", "exact_interp",
        "family", "top3", "max_w", "entropy", "severe_err_share", "penalized_chord_tones", "rewarded_clashes",
        "compat_mae_chord_tone", "compat_mae_extension", "compat_mae_tension", "compat_mae_clash", "spearman", "coverage")


def agg(per: List[Dict]) -> Dict[str, float]:
    w = np.array([p.get("_sup_dur", 0.0) for p in per])
    out = {}
    for k in KEYS:
        x = np.array([p.get(k, np.nan) for p in per], float)
        ok = np.isfinite(x) & (w > 0)
        out[k] = float(np.sum(x[ok] * w[ok]) / w[ok].sum()) if ok.any() else np.nan
    return out


def run_many(recs: List[Dict], cfg: Dict, fit: Dict) -> List[Dict[str, np.ndarray]]:
    """run() for every recording; HMM configurations use the exact batched forward-backward."""
    if cfg.get("method") == "production" or not cfg.get("p_stay"):
        return [run(r, cfg, fit) for r in recs]
    em = []
    for r in recs:
        b = q = None
        if cfg.get("beta"):
            b, q = bass_evidence(r, cfg["bass"])
        em.append(BI.emissions(r["V"], cfg, fit, b, q, r.get("Ic")))
    Ls = [np.exp(g - g.max(1, keepdims=True)) for g, _, _ in em]
    Asw = fit["A_interp"] if cfg.get("learned") else None
    outs = []
    order = np.argsort([len(l) for l in Ls])               # batch sequences of similar length
    res = [None] * len(Ls)
    for chunk in np.array_split(order, max(1, len(order) // 48)):
        post = BI.forward_backward_batch([Ls[i] for i in chunk], Asw, [em[i][2] for i in chunk])
        for i, pst in zip(chunk, post):
            res[i] = pst
    for (g, abst, p), Wi in zip(em, res):
        outs.append(BI.finalize(Wi, abst, cfg))
    return outs


def evaluate(recs: List[Dict], cfg: Dict, fit: Dict, mask_key: Optional[str] = None) -> List[Dict]:
    out = []
    for r, o in zip(recs, run_many(recs, cfg, fit)):
        m = metrics(o, r, r.get(mask_key) if mask_key else None)
        m["id"] = r["id"]
        out.append(m)
    return out


def grid(dev_sets: Dict[str, List[Dict]], base: Dict, space: Dict[str, list], fit: Dict, criteria=("compat_mae", "compat_mse", "nll_interp")):
    """Exhaustive grid; criterion = mean over dev sets (each set weighted equally) of the set's aggregate."""
    rows = []
    keys = list(space)
    for vals in itertools.product(*[space[k] for k in keys]):
        cfg = json.loads(json.dumps(base))
        for k, v in zip(keys, vals):
            if "." in k:
                a, b2 = k.split(".")
                cfg[a][b2] = v
            else:
                cfg[k] = json.loads(json.dumps(v))
        per = {n: agg(evaluate(rs, cfg, fit)) for n, rs in dev_sets.items()}
        row = {"cfg": cfg, "per_set": per}
        for c in set(criteria) | {"compat_mae", "compat_mse", "nll_interp", "root_interp", "exact"}:
            row[c] = float(np.mean([p[c] for p in per.values()]))
        rows.append(row)
    best = {c: min(rows, key=lambda r: r[c]) for c in criteria}
    return {"rows": rows, "best": best}


# ------------------------------------------------------------------ fitted components (dev only)

def fit_transitions(bb_dev: List[Dict]) -> np.ndarray:
    seqs = [r["refs"]["interp"] for r in bb_dev]
    return BI.interp_transitions(seqs)


def learn_bass_table(recs: List[Dict], bcfg: Dict, min_q: float = 0.5) -> Dict[str, list]:
    """Empirical P(observed bass interval | quality) from dev segments with a supported reference and q >= min_q."""
    acc = {q: np.zeros(12) for q in BI.QUALS}
    for r in recs:
        b, q = bass_evidence(r, bcfg)
        ri, dur = r["refs"]["interp"], r["dur"]
        for i in np.flatnonzero((ri >= 0) & (q >= min_q)):
            qq, root = BI.INTERPS[ri[i]]
            acc[qq] += np.roll(b[i], -root) * dur[i]
    pooled = sum(acc.values()); pooled = pooled / max(pooled.sum(), 1e-12)
    alpha = 10.0      # seconds of pseudo-evidence: qualities with little dev data back off to the pooled table
    return {q: ((v + alpha * pooled) / (v.sum() + alpha)).tolist() for q, v in acc.items()}


def p_tables(learned: Optional[Dict[str, list]] = None) -> Dict[str, np.ndarray]:
    out = {"root": BI.p_table("root", rho=0.7), "root9": BI.p_table("root", rho=0.9), "tones": BI.p_table("tones"),
           "inversion": BI.p_table("inversion", rho=0.6)}
    if learned is not None:
        out["empirical"] = BI.p_table("empirical", learned)
    return out


# ------------------------------------------------------------------ evaluation subsets

def masks(r: Dict) -> Dict[str, np.ndarray]:
    """Segment subsets. Segments are beats, so a run of one segment with the same reference label is a one-beat chord."""
    lab = np.array(r["labels"], object)
    n = len(lab)
    same_prev = np.r_[False, lab[1:] == lab[:-1]]
    same_next = np.r_[lab[:-1] == lab[1:], False]
    run_start = ~same_prev
    run_id = np.cumsum(run_start) - 1
    run_len = np.bincount(run_id)[run_id]
    pur = np.asarray(r.get("purity", np.ones(n)), float)
    boundary = ~same_prev | ~same_next | (pur < 0.9)
    out = {"all": np.ones(n, bool), "one_beat_chord": run_len == 1, "le_two_beat_chord": run_len <= 2,
           "boundary": boundary, "interior": ~boundary, "inverted": r["refs"]["inverted"],
           "root_position": r["refs"]["chord"] & ~r["refs"]["inverted"]}
    roles = np.array(r.get("gt_bass_role", ["?"] * n), object)
    if "gt_bass_role" in r:
        for role in ("root", "third", "fifth", "seventh", "passing", "pedal", "anticipation", "none"):
            out[f"bass_{role}"] = roles == role
        gb = np.asarray(r["gt_bass_pc"])
        out["bass_not_root"] = (gb >= 0) & (gb != r["refs"]["root"]) & r["refs"]["chord"]
    return out


def boot_agg(per: List[Dict], keys=KEYS, n_boot=2000, seed=20261130, groups=None) -> Dict[str, Dict]:
    """Supported-duration-weighted mean over recordings, cluster bootstrap over groups (default: recordings)."""
    rng = np.random.default_rng(seed)
    w = np.array([p.get("_sup_dur", 0.0) for p in per])
    g = np.array(groups if groups is not None else list(range(len(per))), object)
    ug = list(dict.fromkeys(g.tolist()))
    gi = np.array([ug.index(x) for x in g])
    out = {}
    B = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    cnt = np.stack([np.bincount(b, minlength=len(ug)) for b in B])[:, gi]          # (n_boot, n_rec) multiplicity
    for k in keys:
        x = np.array([p.get(k, np.nan) for p in per], float)
        ok = np.isfinite(x) & (w > 0)
        if not ok.any():
            continue
        xw, ww = np.where(ok, x * w, 0), np.where(ok, w, 0)
        bs = (cnt * xw).sum(1) / np.clip((cnt * ww).sum(1), 1e-12, None)
        out[k] = {"mean": float(xw.sum() / ww.sum()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def boot_paired(pa: List[Dict], pb: List[Dict], key="compat_mae", n_boot=2000, seed=20261130, groups=None) -> Dict:
    """b - a, weights = a's supported duration, cluster bootstrap."""
    rng = np.random.default_rng(seed)
    a = np.array([p.get(key, np.nan) for p in pa], float); b = np.array([p.get(key, np.nan) for p in pb], float)
    w = np.array([p.get("_sup_dur", 0.0) for p in pa])
    ok = np.isfinite(a) & np.isfinite(b) & (w > 0)
    if not ok.any():
        return {}
    g = np.array(groups if groups is not None else list(range(len(pa))), object)
    ug = list(dict.fromkeys(g[ok].tolist())); gi = np.array([ug.index(x) for x in g[ok]])
    d, ww = (b - a)[ok], w[ok]
    B = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    cnt = np.stack([np.bincount(x, minlength=len(ug)) for x in B])[:, gi]
    bs = (cnt * d * ww).sum(1) / (cnt * ww).sum(1)
    return {"diff": float((d * ww).sum() / ww.sum()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n": int(ok.sum()), "better": int((d < 0).sum()), "worse": int((d > 0).sum())}
