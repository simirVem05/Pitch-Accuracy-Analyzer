#!/usr/bin/env python3
"""Billboard dev selection (NNLS treble = A, NNLS bass chroma = B). Transitions and the empirical bass table are
fitted on Billboard dev references only. -> results/bb_select.json"""
from __future__ import annotations

import exp as X
import select_cfg as SC
import cb


def main():
    dev = X.load_billboard("dev")
    A = X.fit_transitions(dev)
    tab = X.learn_bass_table(dev, {"q_mode": "conc"}, min_q=0.0)
    fit = {"A_interp": A, "p_tables": X.p_tables(tab)}
    res = SC.select_all({"bb_dev": dev}, fit, {"q_mode": ["conc", "energy", "one"]}, log=lambda *a: print(*a, flush=True))
    res["empirical_table"] = tab
    cb.dump("bb_select.json", SC.to_json(res))


if __name__ == "__main__":
    main()
