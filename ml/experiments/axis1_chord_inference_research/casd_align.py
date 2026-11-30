#!/usr/bin/env python3
"""
Align CASD (YouTube timing) to McGill Billboard (original-recording timing) per song. Billboard ID = CASD bbid.
Recording identity is verified, not assumed: CASD expert-majority (root, family) on a 0.1 s grid vs Billboard's own
independent annotation (full.lab), over lags -40..+40 s. Accepted if the best-lag agreement >= 0.6 and exceeds the
95th percentile of all other lags (more than 1 s away) by >= 0.25. Writes results/casd_alignment.json.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

import casd_ambiguity as CA
import common as C

STEP = 0.1


def rf_grid(intervals, t_end):
    g = np.arange(0, t_end, STEP)
    out = np.full(g.size, "", object)
    for a, b, lab in intervals:
        c = C.parse(lab)
        if c.is_chord:
            out[(g >= a) & (g < b)] = f"{c.root}:{C.family(c)}"
    return out


def main():
    res = {}
    for s in CA.load():
        P = [[C.parse(l) for l in L] for L in s["labels"]]
        maj = []
        for t in range(len(s["times"])):
            cnt = Counter(f"{p[t].root}:{C.family(p[t])}" for p in P if p[t].is_chord)
            maj.append(cnt.most_common(1)[0][0] if cnt else "")
        casd = np.full(int(np.ceil((s["times"][-1] + s["dur"][-1]) / STEP)), "", object)
        g = np.arange(casd.size) * STEP
        for t0, d, lab in zip(s["times"], s["dur"], maj):
            casd[(g >= t0) & (g < t0 + d)] = lab
        lab = [l.rstrip("\n").split("\t") for l in open(C.BILLBOARD / f"{s['id']:04d}" / "full.lab") if l.count("\t") >= 2]
        bb = rf_grid([(float(a), float(b), c) for a, b, c in lab], float(lab[-1][1]))
        lags = np.arange(-400, 401)
        agr = []
        for L in lags:
            # casd time t  <->  billboard time t + L*STEP
            i0, i1 = max(0, -L), min(casd.size, bb.size - L)
            if i1 - i0 < 300:
                agr.append(0.0); continue
            a, b = casd[i0:i1], bb[i0 + L:i1 + L]
            m = (a != "") & (b != "")
            agr.append(float(np.mean(a[m] == b[m])) if m.sum() > 100 else 0.0)
        agr = np.array(agr)
        k = int(np.argmax(agr))
        others = agr[np.abs(lags - lags[k]) > 10]
        ok = bool(agr[k] >= 0.6 and agr[k] - np.percentile(others, 95) >= 0.25)
        res[s["id"]] = {"title": s["title"], "artist": s["artist"], "lag_s": float(lags[k] * STEP), "agreement": float(agr[k]),
                        "p95_other_lags": float(np.percentile(others, 95)), "accepted": ok,
                        "casd_duration_s": float(s["times"][-1] + s["dur"][-1]), "billboard_duration_s": float(lab[-1][1])}
    acc = [v for v in res.values() if v["accepted"]]
    summary = {"songs": len(res), "accepted": len(acc), "rule": __doc__.split("Recording identity")[1].strip(),
               "agreement_accepted_median": float(np.median([v["agreement"] for v in acc])) if acc else None, "per_song": res}
    C.dump("casd_alignment.json", summary)
    print(len(res), "accepted", len(acc))
    for k, v in sorted(res.items(), key=lambda kv: kv[1]["agreement"])[:12]:
        print(k, v["title"][:28], v["lag_s"], round(v["agreement"], 3), round(v["p95_other_lags"], 3), v["accepted"])


if __name__ == "__main__":
    main()
