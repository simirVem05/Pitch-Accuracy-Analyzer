#!/usr/bin/env python3
"""
Research reference outputs for the production parity check (backend finalization, 2026-12-01).

Runs the FROZEN research implementation (ml/experiments/axis1_bass_aware_inference, configuration
frozen_audio.json -> compat_mse.F_pyin) from the PRE-MIGRATION revision, because that code imports the
retired production Axis 1 module. Usage:

  git worktree add /tmp/pam_premigration dcdc67e8
  ln -s "$PWD/data" /tmp/pam_premigration/data
  python ml/experiments/backend_finalization/research_reference.py --premigration /tmp/pam_premigration

Writes data/experiment_archives/backend_finalization/research_reference/ (Git-ignored):
  transitions.npz                the research switch matrix A (132 x 132) and the unsmoothed counts (11 x 12 x 11)
  inference/<source>__<id>__<cond>.npz   inputs (V, Ic, edges, cached pYIN track) and every stage output
                                 (b, q, cosine A, bass B, logits g, weights Wi / Ws, compatibility H)
  extraction/<name>.npz          fresh float64 pYIN tracks (t, f0, conf, pc) + aggregated b, q
  paradise.npz / paradise.json   the research Paradise run of F_pyin @ intermediate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--premigration", required=True, help="checkout of revision dcdc67e8 with data/ linked in")
    ap.add_argument("--extraction-p2", type=int, default=4, help="P2 pieces (x clean/demucs) re-extracted fresh")
    args = ap.parse_args()
    root = Path(args.premigration).resolve()
    sys.path[:0] = [str(root / "ml/experiments/axis1_bass_aware_inference")]
    import cb  # noqa: E402  (pre-migration research modules)
    assert Path(cb.__file__).resolve().is_relative_to(root), cb.__file__
    import bass_extract as BX
    import bassagg as BA
    import bassinf as BI
    import exp as X
    out = Path(__file__).resolve().parents[3] / "data/experiment_archives/backend_finalization/research_reference"
    (out / "inference").mkdir(parents=True, exist_ok=True)
    (out / "extraction").mkdir(parents=True, exist_ok=True)

    fr = json.load(open(cb.RESULTS / "frozen_audio.json"))
    cfg = fr["frozen"]["compat_mse"]["F_pyin"]
    bb_dev = X.load_billboard("dev")
    A = X.fit_transitions(bb_dev)
    nq = len(BI.QUALS)
    counts = np.zeros((nq, 12, nq), dtype=np.int64)
    for r in bb_dev:
        s = r["refs"]["interp"]
        for a, b in zip(s[:-1], s[1:]):
            if a < 0 or b < 0 or a == b:
                continue
            counts[BI.QIDX[a], (BI.ROOT[b] - BI.ROOT[a]) % 12, BI.QIDX[b]] += 1
    np.savez(out / "transitions.npz", A=A, counts=counts, quals=np.array(BI.QUALS), n_songs=len(bb_dev),
             song_ids=np.array([r["id"] for r in bb_dev]))
    del bb_dev
    tables = X.p_tables()
    for k, tab in fr["empirical_tables"].items():
        tables[f"empirical|{k}"] = BI.p_table("empirical", tab)
    fit = {"A_interp": A, "p_tables": tables}
    json.dump({"cfg": cfg, "revision_note": "pre-migration research code"}, open(out / "config.json", "w"), indent=1)
    print("config", cfg, flush=True)

    # ---- inference parity fixtures (cached research pYIN tracks as the shared input)
    n = 0
    for src in ("suite", "p2"):
        for split in ("dev", "eval"):
            for cond in ("demucs", "clean"):
                for r in X.load_audio(src, split, cond, ("pyin",)):
                    tr = r["tracks"]["pyin"]
                    b, q = X.bass_evidence(r, cfg["bass"])
                    Acos = BI.cosine_sets(r["V"])[:, BI.SET_OF]
                    T = tables["inversion"]
                    B = BI.bass_scores(b, q, T)
                    g, abst, p = BI.emissions(r["V"], cfg, fit, b, q, r.get("Ic"))
                    o = BI.infer(r["V"], cfg, fit, b, q, r.get("Ic"))
                    np.savez(out / "inference" / f"{src}__{r['id']}__{cond}.npz", V=r["V"], Ic=r["Ic"], edges=r["edges"],
                             tuning=r["tuning_semitones"], t=tr["t"], f0=tr["f0"], conf=tr["conf"], pc=tr["pc"],
                             b=b, q=q, A=Acos, B=B, g=g, abst=abst, Wi=o["Wi"], Ws=o["Ws"], H=o["H"])
                    n += 1
    print("inference fixtures", n, flush=True)

    # ---- fresh extraction (float64, no cache) on BS recordings and a few P2 pieces
    import soundfile as sf
    items = []
    for d in sorted((cb.ARCHIVE / "suite").iterdir()):
        if (d / "ground_truth.json").exists():
            items += [("suite", d.name, c, (d if c == "clean" else d / "demucs") / "bass.wav") for c in ("clean", "demucs")]
    p2 = sorted(d for d in (cb.ARCHIVE / "p2").iterdir() if (d / "ground_truth.json").exists())[: args.extraction_p2]
    for d in p2:
        items += [("p2", d.name, c, (d if c == "clean" else d / "demucs") / "bass.wav") for c in ("clean", "demucs")]
    import pickle
    for src, rid, cond, wav in items:
        feat = pickle.load(open(cb.ARCHIVE / "features" / src / f"{rid}__{cond}.pkl", "rb"))
        y, sr = sf.read(str(wav), dtype="float32")
        y = y if y.ndim == 1 else y.mean(1)
        tr = BX.pyin_track(y, sr, feat["tuning_semitones"])
        b, q = BA.aggregate(tr, feat["edges"], "longest", 0.1)
        np.savez(out / "extraction" / f"{src}__{rid}__{cond}.npz", t=tr["t"], f0=tr["f0"], conf=tr["conf"], pc=tr["pc"],
                 b=b, q=q, edges=feat["edges"], tuning=feat["tuning_semitones"], wav=str(wav), sr=sr)
    print("extraction fixtures", len(items), flush=True)

    # ---- Paradise: research flow of paradise_bass.py for F_pyin @ intermediate
    sys.path.insert(0, str(cb.PREV))
    import paradise_diagnostic as PD
    AX = cb.AX
    notes = json.load(open(PD.D / "notes.json"))
    local = [x["axis1"]["local_harmonic_reference"] for x in notes]
    ctx, edges, V = PD.context()
    st = AX.segment_state(V)
    y, sr = sf.read(str(PD.D / "stems" / "bass.wav"), dtype="float32")
    y = y if y.ndim == 1 else y.mean(1)
    tr = BX.pyin_track(y, sr, ctx.tuning_semitones)
    r = {"id": "paradise", "source": "paradise", "V": V, "dur": np.diff(edges), "Ic": st.Ic, "edges": edges,
         "tracks": {"pyin": tr}, "bass_cache": {}}
    o = X.run(r, cfg, fit)
    orig = AX.segment_compatibility

    def patched(s, _H=o["H"], _orig=orig):
        d = _orig(s); d["H"] = _H.copy(); return d
    AX.segment_compatibility = patched
    try:
        sc = PD.score_notes(notes, edges, o["Ws"], local)
    finally:
        AX.segment_compatibility = orig
    tl = PD.timeline_stats(o["Ws"], np.where(np.isnan(o["Ws"][:, 0]), "INSUFFICIENT", "SCORED"), edges)
    b, q = X.bass_evidence(r, cfg["bass"])
    np.savez(out / "paradise.npz", V=V, Ic=st.Ic, edges=edges, tuning=ctx.tuning_semitones, t=tr["t"], f0=tr["f0"],
             conf=tr["conf"], pc=tr["pc"], b=b, q=q, Wi=o["Wi"], Ws=o["Ws"], H=o["H"], per_note_H=sc["per_note_H"])
    json.dump({"harmonic_fit_index": sc["harmonic_fit_index"], "context_adjusted_index": sc["context_adjusted_index"],
               "notes_scored": sc["notes_scored"], "F5_share": tl["F5_share"], "F_family_share": tl["F_family_share"],
               "Bb_family_share": tl["Bb_family_share"], "one_beat_flips": tl["one_beat_flips"],
               "top_chord_changes": tl["top_chord_changes"]}, open(out / "paradise.json", "w"), indent=1)
    print("paradise", round(sc["harmonic_fit_index"], 4), round(sc["context_adjusted_index"], 4), flush=True)


if __name__ == "__main__":
    main()
