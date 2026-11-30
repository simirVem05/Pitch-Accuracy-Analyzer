#!/usr/bin/env python3
"""
Paradise (Sade) after freezing -- diagnostic only, never used for selection.

Same saved stems and the same 278 notes as production. Only the chord weights change; note aggregation, the local-
reference mask, the informativeness abstention, Table B and the context rules are the production functions (via the
previous investigation's paradise_diagnostic.score_notes, which reproduces the stored index 0.7483 / 0.7606).
For interpretation-level candidates the per-segment point H comes from the interpretation weights (each
interpretation's own Table B row); rule band and identity spread stay the production set-level quantities.

Reports per candidate: index, context-adjusted index, top-chord shares (F5, F family, Fm/Fm7, Bb family, Bb vs Bb7),
flicker, the bass timeline summary (bass pitch-class shares, share of beats where the bass is the top chord's root, a
chord tone, or neither), inversion share among top interpretations, and per-note index changes.
-> results/paradise_bass.json; per-beat timeline in the archive.
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter

import numpy as np

import cb

C, AX = cb.C, cb.AX
sys.path.insert(0, str(cb.PREV))
import paradise_diagnostic as PD  # noqa: E402

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def main():
    import soundfile as sf
    import bass_extract as BX
    import bassinf as BI
    import eval_frozen as EF
    import exp as X
    notes = json.load(open(PD.D / "notes.json"))
    local = [x["axis1"]["local_harmonic_reference"] for x in notes]
    ctx, edges, V = PD.context()
    st = AX.segment_state(V)
    stored = json.load(open(PD.D / "metrics.json"))["axis1"]
    base = PD.score_notes(notes, edges, st.weights, local)
    check = {"reproduced_index": base["harmonic_fit_index"], "stored_index": stored["harmonic_fit_index"],
             "reproduced_ctx": base["context_adjusted_index"], "stored_ctx": stored.get("context_adjusted_index")}
    print("check", check, flush=True)
    y, sr = sf.read(str(PD.D / "stems" / "bass.wav"), dtype="float32")
    y = y if y.ndim == 1 else y.mean(1)
    tracks = BX.run_all(y, sr, ctx.tuning_semitones, which=["pyin", "crepe_tiny", "cqt_chroma", "hsum"])
    r = {"id": "paradise", "source": "paradise", "V": V, "dur": np.diff(edges), "Ic": st.Ic, "edges": edges, "tracks": tracks,
         "bass_cache": {}}
    frozen, fit = EF.fit_for("audio")
    cands = {"baseline": {"method": "production"}}
    for crit in ("compat_mae", "compat_mse", "nll_interp"):
        for fam in ("A", "B", "C", "D", "E", "F", "F_sets", "F_pyin"):
            cands[f"{fam}@{crit}"] = frozen[crit][fam]
    out = {"check": check, "tuning_cents": ctx.tuning_cents, "n_beats": len(V), "candidates": {}}
    timelines = {}
    seg = np.diff(edges)
    for name, cfg in cands.items():
        if name == "baseline":
            Ws = st.weights; Wi = BI.production(V)["Wi"]; Hs = None
        else:
            o = X.run(r, cfg, fit); Ws, Wi, Hs = o["Ws"], o["Wi"], o["H"]
        sc = PD.score_notes(notes, edges, Ws, local)
        if Hs is not None and not cfg.get("sets_only"):
            # point H from interpretation weights; production aggregation and context rules
            from types import SimpleNamespace
            orig = AX.segment_compatibility
            def patched(s, _H=Hs, _orig=orig):
                d = _orig(s); d["H"] = _H.copy(); return d
            AX.segment_compatibility = patched
            try:
                sc = PD.score_notes(notes, edges, Ws, local)
            finally:
                AX.segment_compatibility = orig
        tl = PD.timeline_stats(Ws, st.status if name == "baseline" else np.where(np.isnan(Ws[:, 0]), "INSUFFICIENT", "SCORED"), edges)
        valid = ~np.isnan(Wi[:, 0])
        ti = np.nan_to_num(Wi).argmax(1)
        names = np.array([f"{NAMES[BI.ROOT[i]]}:{BI.INTERPS[i][0]}" for i in ti], object)
        bb = {k: float(seg[valid & np.isin(names, list(v))].sum() / seg[valid].sum()) for k, v in
              {"Bb_triad": ["A#:maj"], "Bb7": ["A#:dom7"], "Bbmaj7": ["A#:maj7"], "Fm": ["F:min"], "Fm7": ["F:min7"], "F5": ["F:power"]}.items()}
        rec = {"harmonic_fit_index": sc["harmonic_fit_index"], "context_adjusted_index": sc["context_adjusted_index"],
               "notes_scored": sc["notes_scored"], "timeline": tl, "interp_shares": bb,
               "top_interps": Counter(names[valid].tolist()).most_common(8),
               "per_note_change_vs_baseline": None}
        if name != "baseline":
            d = sc["per_note_H"] - base["per_note_H"]
            ok = np.isfinite(d)
            rec["per_note_change_vs_baseline"] = {"mean_abs": float(np.mean(np.abs(d[ok]))), "share_gt_0.1": float(np.mean(np.abs(d[ok]) > 0.1)),
                                                 "share_full_tier": float(np.mean(np.abs(d[ok]) >= 0.33))}
        if cfg.get("beta"):
            b, q = X.bass_evidence(r, cfg["bass"])
            bp = b.argmax(1)
            hasb = q >= 0.5
            root = BI.ROOT[ti]
            tones = np.array([((bp[i] - BI.ROOT[ti[i]]) % 12) in AX.QUALITIES[BI.INTERPS[ti[i]][0]] for i in range(len(ti))])
            rec["bass"] = {"reliable_share": float(seg[hasb].sum() / seg.sum()),
                           "bass_pc_shares_reliable": {NAMES[k]: float(seg[hasb & (bp == k)].sum() / max(seg[hasb].sum(), 1e-9)) for k in range(12)},
                           "bass_is_top_root": float(seg[hasb & valid & (bp == root)].sum() / max(seg[hasb & valid].sum(), 1e-9)),
                           "bass_is_other_chord_tone": float(seg[hasb & valid & (bp != root) & tones].sum() / max(seg[hasb & valid].sum(), 1e-9)),
                           "bass_not_in_top_chord": float(seg[hasb & valid & ~tones].sum() / max(seg[hasb & valid].sum(), 1e-9))}
        out["candidates"][name] = rec
        timelines[name] = {"top": names.tolist(), "Wi_max": np.nan_to_num(Wi).max(1).tolist()}
        print(name, round(rec["harmonic_fit_index"], 4), round(rec["context_adjusted_index"], 4), tl["F5_share"], tl["one_beat_flips"], flush=True)
    # bass timeline (pYIN, conf aggregation) independent of any candidate
    import bassagg as BA
    b, q = BA.aggregate(tracks["pyin"], edges, "conf")
    out["bass_timeline_pyin"] = {"reliable_share": float(seg[q >= 0.5].sum() / seg.sum()),
                                 "pc_shares_reliable": {NAMES[k]: float(seg[(q >= 0.5) & (b.argmax(1) == k)].sum() / max(seg[q >= 0.5].sum(), 1e-9)) for k in range(12)}}
    cb.dump("paradise_bass.json", out)
    (cb.ARCHIVE / "paradise").mkdir(parents=True, exist_ok=True)
    pickle.dump({"edges": edges, "timelines": timelines, "bass_b": b, "bass_q": q}, open(cb.ARCHIVE / "paradise" / "timelines.pkl", "wb"))


if __name__ == "__main__":
    main()
