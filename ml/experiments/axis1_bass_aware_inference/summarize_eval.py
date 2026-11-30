#!/usr/bin/env python3
"""Compact tracked summaries (results/eval_<set>_summary.json) from the full Git-ignored evaluation records."""
from __future__ import annotations

import json

import cb

KEEP = ("all", "one_beat_chord", "le_two_beat_chord", "boundary", "interior", "inverted", "root_position", "bass_not_root")


def main():
    full = cb.ARCHIVE / "results_full"
    for f in sorted(full.glob("eval_*.json")):
        d = json.load(open(f))
        s = {"status": d.get("status"), "full_record": f"data/experiment_archives/axis1_bass_aware_inference/results_full/{f.name}"}
        for cond, r in d.items():
            if not isinstance(r, dict) or "compat_mae" not in r:
                continue
            s[cond] = {"n_recordings": r.get("n_recordings"), "n_groups": r.get("n_groups")}
            for crit in ("compat_mae", "compat_mse", "nll_interp"):
                fams = r[crit]["families"]
                s[cond][crit] = {
                    "configs": {f_: v["cfg"] for f_, v in fams.items()},
                    "subsets": {f_: {sn: {**{k: round(x["mean"], 5) for k, x in sv.items() if isinstance(x, dict) and k in
                                             ("compat_mae", "compat_mse", "nll_interp", "root_interp", "exact")}, "n_segments": sv.get("_n_segments")}
                                     for sn, sv in v["subsets"].items() if sn in KEEP} for f_, v in fams.items()},
                    "paired_compat_mae": {k: v.get("compat_mae") for k, v in r[crit]["paired"].items()},
                    "paired_root_interp": {k: v.get("root_interp") for k, v in r[crit]["paired"].items()}}
        (cb.RESULTS / f.name.replace(".json", "_summary.json")).write_text(json.dumps(s, indent=1))
        print(f.name)


if __name__ == "__main__":
    main()
