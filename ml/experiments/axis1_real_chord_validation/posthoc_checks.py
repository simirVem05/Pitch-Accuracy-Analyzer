"""
Post-hoc diagnostics for axis1_real_chord_validation — written AFTER seeing results.json. Not pre-registered;
nothing here changes labels, methods, or the reported primary results.

  1. Split of the pre-registered "triad_vs_seventh" confusion bucket, which also catches power <-> triad:
     third missing/added vs seventh added/missing vs other one-tone difference.
  2. Label time-shift diagnostic: method A accuracy with all labels shifted by -1.0 .. +1.0 s. If the vocal-only
     alignment were off by a beat, accuracy would peak away from 0. Uses chroma, so it is a diagnostic only.
  3. Accuracy inside the saved beat-tracked span vs on the extrapolated segment grid.
  4. Most common (label -> prediction) pairs per song.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_chord_validation as RV  # noqa: E402


def one_tone_kind(pred: int, pcs: frozenset, root: int) -> str:
    P = RV.VOC.pitch_sets[pred]
    d = P ^ pcs
    (x,) = tuple(d)
    iv = (x - root) % 12
    if iv in (3, 4):
        return "third_missing" if x in pcs else "third_added"
    if iv in (10, 11):
        return "seventh_added" if x in P else "seventh_missing"
    return f"other_one_tone(iv={iv})"


def main() -> int:
    labels, _ = RV.load_labels([RV.HOOK_CSV])
    out = {"note": "post hoc; not pre-registered; diagnostics only", "one_tone_split": {}, "time_shift": {}, "beat_span": {}, "pairs": {}}
    cache = {s: RV.song_methods(s) for s in sorted(labels)}
    for m in ("A", "B"):
        acc = {}
        tot = 0.0
        for s, S in cache.items():
            sl = RV.segment_labels(S["edges"], labels[s])
            top = RV.G.top_of(S["W"][m])
            for j, x in enumerate(sl):
                if x["status"] != "label" or x["label"]["kind"] != "chord" or x["label"]["set_idx"] < 0:
                    continue
                lab = x["label"]
                c = RV.confusion(int(top[j]), lab)
                d = float(S["dur"][j])
                tot += d
                if c == "triad_vs_seventh":
                    k = one_tone_kind(int(top[j]), lab["pcs"], lab["root"])
                    acc[k] = acc.get(k, 0.0) + d
        out["one_tone_split"][m] = {k: v / tot for k, v in sorted(acc.items(), key=lambda kv: -kv[1])}
    for shift in np.round(np.arange(-1.0, 1.01, 0.1), 2):
        num = den = rnum = 0.0
        for s, S in cache.items():
            ls = [{**l, "start": l["start"] + shift, "end": l["end"] + shift} for l in labels[s]]
            sl = RV.segment_labels(S["edges"], ls)
            top = RV.G.top_of(S["W"]["A"])
            for j, x in enumerate(sl):
                if x["status"] != "label" or x["label"]["kind"] != "chord" or x["label"]["set_idx"] < 0:
                    continue
                d = float(S["dur"][j])
                den += d
                num += d * (top[j] == x["label"]["set_idx"])
                rnum += d * (top[j] >= 0 and x["label"]["root"] in {r for _, r in RV.members(int(top[j]))})
        out["time_shift"][f"{shift:+.1f}"] = {"exact_set": num / den, "root": rnum / den}
    for s, S in cache.items():
        b = S["h"]["beat_times_s"]
        sl = RV.segment_labels(S["edges"], labels[s])
        top = RV.G.top_of(S["W"]["A"])
        for j, x in enumerate(sl):
            if x["status"] != "label" or x["label"]["kind"] != "chord" or x["label"]["set_idx"] < 0:
                continue
            inside = b.size > 1 and b[0] <= S["edges"][j] < b[-1]
            k = "inside_beat_span" if inside else "extrapolated_grid"
            d = out["beat_span"].setdefault(k, {"seconds": 0.0, "correct": 0.0})
            d["seconds"] += float(S["dur"][j])
            d["correct"] += float(S["dur"][j]) * (top[j] == x["label"]["set_idx"])
            pr = out["pairs"].setdefault(s, {})
            key = f"{x['label']['name']} -> {RV.set_name(int(top[j]))}"
            pr[key] = pr.get(key, 0.0) + float(S["dur"][j])
    for k, d in out["beat_span"].items():
        d["accuracy"] = d["correct"] / d["seconds"] if d["seconds"] else None
    out["pairs"] = {s: dict(sorted(p.items(), key=lambda kv: -kv[1])[:5]) for s, p in out["pairs"].items()}
    out["tuning_cents"] = {s: float(S["tuning"] * 100) for s, S in cache.items()}
    (HERE / "posthoc_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("one_tone_split", "time_shift", "beat_span")}, indent=1))
    for s, p in out["pairs"].items():
        print(s[:40], {k: round(v, 1) for k, v in p.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
