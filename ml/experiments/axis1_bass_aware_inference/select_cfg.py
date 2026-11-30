"""
Staged dev selection for the ablation families (research only).

  A  cosine                       tau
  B  cosine + bass                tau x bass (beta, table, bass params)
  C  cosine + uniform HMM         tau x p_stay
  D  cosine + learned HMM         tau x p_stay
  E  cosine + bass + uniform HMM  (C's tau, p) -> bass grid -> tau x p re-grid
  F  cosine + bass + learned HMM  (D's tau, p) -> bass grid -> tau x p x bass_kappa re-grid (bass-informed transitions)
  F_sets   F's configuration with set-level states (no root choice), tau re-grid

Every grid is evaluated on all dev sets at once; for each criterion (compat_mae = sharp, compat_mse = intermediate,
nll_interp = calibrated) the stage-wise best is carried forward separately. Staging (rather than one joint grid) is
a cost decision recorded in the protocol deviations.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

import exp as X

TAUS = [0.02, 0.03, 0.05, 0.08, 0.12, 0.2]
PSTAY = [0.5, 0.7, 0.8, 0.9, 0.95]
BETAS = [0.25, 0.5, 1.0, 2.0, 3.0]
TABLES = ["root", "root9", "tones", "inversion", "empirical"]
CRITS = ("compat_mae", "compat_mse", "nll_interp")


def _slim(g):
    return {"best": {c: {"cfg": b["cfg"], **{k: b[k] for k in ("compat_mae", "compat_mse", "nll_interp", "root_interp", "exact")}}
                     for c, b in g["best"].items()},
            "n_configs": len(g["rows"]),
            "rows": [{"cfg": r["cfg"], **{k: r[k] for k in ("compat_mae", "compat_mse", "nll_interp", "root_interp", "exact")}} for r in g["rows"]]}


def select_all(dev: Dict[str, List[Dict]], fit: Dict, bass_space: Dict[str, list], log=print) -> Dict:
    out, frozen = {}, {c: {"baseline": {"method": "production"}} for c in CRITS}
    g = X.grid(dev, {}, {"tau": TAUS}, fit); out["A"] = _slim(g)
    for c in CRITS:
        frozen[c]["A"] = g["best"][c]["cfg"]
    bspace = {"beta": BETAS, "bass_table": TABLES}
    for k, v in bass_space.items():          # "bass": list of whole bass configurations; other keys vary one field
        bspace[k if k == "bass" else f"bass.{k}"] = v
    # B: bass on top of cosine, tau re-grid
    for c in CRITS:
        base = dict(frozen[c]["A"], bass={})
        gb = X.grid(dev, base, bspace, fit, criteria=(c,))
        gt = X.grid(dev, gb["best"][c]["cfg"], {"tau": TAUS}, fit, criteria=(c,))
        frozen[c]["B"] = gt["best"][c]["cfg"]; out.setdefault("B", {})[c] = {"bass_stage": _slim(gb)["best"], "tau_stage": _slim(gt)["best"]}
    for fam, learned in (("C", False), ("D", True)):
        g = X.grid(dev, {"learned": learned}, {"tau": TAUS, "p_stay": PSTAY}, fit); out[fam] = _slim(g)
        for c in CRITS:
            frozen[c][fam] = g["best"][c]["cfg"]
        log(fam, {c: round(g["best"][c][c], 4) for c in CRITS})
    for fam, src in (("E", "C"), ("F", "D")):
        for c in CRITS:
            base = dict(frozen[c][src], bass={})
            gb = X.grid(dev, base, bspace, fit, criteria=(c,))
            tspace = {"tau": TAUS, "p_stay": PSTAY}
            if fam == "F":
                tspace["bass_kappa"] = [0.0, 0.5, 1.0]      # bass-informed transitions (self-transition lowered on bass change)
            gt = X.grid(dev, gb["best"][c]["cfg"], tspace, fit, criteria=(c,))
            frozen[c][fam] = gt["best"][c]["cfg"]
            out.setdefault(fam, {})[c] = {"bass_stage": _slim(gb)["best"], "temporal_stage": _slim(gt)["best"]}
            log(fam, c, round(gt["best"][c][c], 4), json.dumps(gt["best"][c]["cfg"]))
    for c in CRITS:
        gs = X.grid(dev, dict(frozen[c]["F"], sets_only=True), {"tau": TAUS}, fit, criteria=(c,))
        frozen[c]["F_sets"] = gs["best"][c]["cfg"]; out.setdefault("F_sets", {})[c] = _slim(gs)["best"]
    # dev summary of every frozen configuration
    summ = {c: {fam: {n: X.agg(X.evaluate(rs, cfg, fit)) for n, rs in dev.items()} for fam, cfg in frozen[c].items()} for c in CRITS}
    return {"search": out, "frozen": frozen, "dev_summary": summ}


def to_json(o):
    return json.loads(json.dumps(o, default=lambda v: v.item() if hasattr(v, "item") else (v.tolist() if isinstance(v, np.ndarray) else str(v))))
