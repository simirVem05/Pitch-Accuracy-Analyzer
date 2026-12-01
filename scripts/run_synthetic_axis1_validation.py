"""
Synthetic-audio end-to-end validation of the canonical backend (Axis 1 chord_v2, Axis 2 model).

  python scripts/run_synthetic_axis1_validation.py generate [--force]
  python scripts/run_synthetic_axis1_validation.py validate
  python scripts/run_synthetic_axis1_validation.py clean    [--force] [--cases 01_major ...]
  python scripts/run_synthetic_axis1_validation.py full     [--force] [--cases ...]
  python scripts/run_synthetic_axis1_validation.py compare
  python scripts/run_synthetic_axis1_validation.py all      [--force]

Data: data/synthetic_axis1_validation/<case>/ (WAVs, ground_truth.json, runs/, demucs/).
Results: ml/experiments/backend_finalization/synthetic/results_summary.json (aggregates + comparison
with the 2026-11-29 consolidated chord_v1 results in ml/experiments/backend_consolidation/synthetic/);
per-note detail in data/experiment_archives/backend_finalization/synthetic/results.json (Git-ignored).

Modes (run directories runs/final_clean and runs/final_full; the earlier runs/consolidated_*, runs/clean,
runs/full, runs/*_v1_historical are historical records and are not rewritten)
  clean : the generated clean stems are handed to the backend in place of Demucs
          (main.separate replaced by a loader). Everything downstream -- tuning, CENS,
          guard, beat tracking, CREPE, canonical segmentation, both axes -- is production code.
  full  : full_mix.wav through the unmodified main.run_analysis: Demucs -> harmony -> CREPE ->
          segmentation -> pYIN bass -> Axis 1 -> Axis 2. Nothing is mocked. The functions are only wrapped
          to *record* their outputs; python/numpy/torch RNGs are seeded so the Demucs random
          time shift is reproducible. The report is disabled, so no data leaves the machine.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore", message=r".*encountered in matmul")
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "backend"), str(REPO / "scripts")]

import synthetic_axis1_audio as S  # noqa: E402
from synthetic_axis1_audio import Case, Chord, Note  # noqa: E402

DATA = REPO / "data" / "synthetic_axis1_validation"
OUT = REPO / "ml" / "experiments" / "backend_finalization" / "synthetic"
ARCHIVE = REPO / "data" / "experiment_archives" / "backend_finalization" / "synthetic"
PREVIOUS_RESULTS = REPO / "ml" / "experiments" / "backend_consolidation" / "synthetic" / "results_summary.json"
PREVIOUS_RUNS = {"clean": "consolidated_clean", "full": "consolidated_full"}     # keys of the previous aggregate
RUNS = {"clean": "final_clean", "full": "final_full"}
STEM_FILES = ("full_mix", "vocals", "other", "bass", "drums")
C, Cs, D, Ds, E, F, Fs, G, Gs, A, As, B = range(12)
TIER_CATEGORY = {0: "chord_tone", 1: "extension", 2: "tension", 3: "clash"}


# ================================================================ score helpers


def prog(spec: List[Tuple[int, str]], beats: float = 4.0) -> List[Chord]:
    return [Chord(i * beats, beats, r, q) for i, (r, q) in enumerate(spec)]


def bars(bar_notes: List[List[Tuple]], labels_by_bar: Optional[Dict[int, Tuple]] = None) -> List[Note]:
    """bar_notes[i] = [(beat_in_bar, dur, midi[, labels]) ...]"""
    out = []
    for i, bn in enumerate(bar_notes):
        for x in bn:
            lab = tuple(x[3]) if len(x) > 3 else ()
            lab = lab + tuple((labels_by_bar or {}).get(i, ()))
            out.append(Note(4.0 * i + x[0], x[1], x[2], lab))
    return out


def chord_tone_melody(chords: List[Chord], pattern=((0, 1), (1, 1), (2, 2)), lo=60, hi=76) -> List[Note]:
    """Chord-tone melody (3rd, 5th, root ...) avoiding repeated pitches across notes (v1 would merge them)."""
    out: List[Note] = []
    prev = None
    centers = (67, 71, 64, 69)
    for i, ch in enumerate(chords):
        pcs = [(ch.root + iv) % 12 for iv in S.QUALITY_IV[ch.quality]]
        order = [pcs[1], pcs[2], pcs[0]] + pcs[3:]
        for j, (b, d) in enumerate(pattern):
            pc = order[j % len(order)]
            c0 = centers[(i + j) % len(centers)]
            m = min((m for m in range(lo, hi + 1) if m % 12 == pc), key=lambda m: abs(m - c0))
            if m == prev:
                pc = order[(j + 1) % len(order)]
                m = min((m for m in range(lo, hi + 1) if m % 12 == pc), key=lambda m: abs(m - c0))
            out.append(Note(ch.start_beat + b, d, m))
            prev = m
    return out


MAJOR_MELODY = [
    [(0, 1, 64), (1, 1, 67), (2, 2, 72)], [(0, 2, 69), (2, 1, 72), (3, 1, 65)],
    [(0, 1, 71), (1, 1, 74), (2, 2, 67)], [(0, 2, 72)],
    [(0, 1, 67), (1, 1, 64), (2, 2, 60)], [(0, 1, 65), (1, 1, 69), (2, 2, 72)],
    [(0, 2, 74), (2, 1, 71), (3, 1, 67)], [(0, 2, 64), (2, 2, 67)], [(0, 3, 72)],
]
MAJOR_PROG = [(C, "maj"), (F, "maj"), (G, "maj"), (C, "maj")] * 2 + [(C, "maj")]


def cases() -> List[Case]:
    cs: List[Case] = []
    cs.append(Case("01_major", "Simple major chords C-F-G-C", ("major_triads", "chord_tone_melody"), 100.0,
                   prog(MAJOR_PROG), bars(MAJOR_MELODY), seed=1,
                   notes_md="Chord-tone melody over C F G C (x2) + C."))
    # 02 minor: pass A quality-correct, pass B quality-conflicting thirds, same rhythm
    m2 = [
        [(0, 1, 69), (1, 1, 72), (2, 2, 76)], [(0, 2, 74), (2, 1, 69), (3, 1, 65)],
        [(0, 1, 68), (1, 1, 71), (2, 2, 76)], [(0, 1, 71, ("extension_9",)), (1, 1, 72), (2, 2, 76)],
        [(0, 1, 69), (1, 1, 73, ("wrong_third_major_over_minor",)), (2, 2, 76)],
        [(0, 2, 74), (2, 1, 69), (3, 1, 66, ("wrong_third_major_over_minor",))],
        [(0, 1, 67, ("wrong_third_minor_over_major",)), (1, 1, 71), (2, 2, 76)],
        [(0, 1, 71, ("extension_9",)), (1, 1, 72), (2, 2, 76)], [(0, 3, 69)],
    ]
    cs.append(Case("02_minor", "Minor harmony Am-Dm-E-Am; pass B swaps chord thirds", ("minor_triads", "major_vs_minor_quality", "paired_A_B"),
                   100.0, prog([(A, "min"), (D, "min"), (E, "maj"), (A, "min")] * 2 + [(A, "min")]),
                   bars(m2, {i: ("pass_A",) for i in range(4)} | {i: ("pass_B",) for i in range(4, 8)}), seed=2,
                   notes_md="Pass A (bars 1-4) quality-correct; pass B (bars 5-8) same rhythm, C#/Am, F#/Dm, G/E."))
    m3 = [
        [(0, 1, 64), (1, 1, 71), (2, 2, 74, ("extension_9",))],
        [(0, 1, 72), (1, 1, 71, ("extension_9",)), (2, 2, 74, ("extension_11",))],
        [(0, 1, 69), (1, 1, 76, ("extension_9",)), (2, 2, 71, ("extension_13",))],
        [(0, 1, 65), (1, 1, 69, ("extension_9",)), (2, 2, 76, ("extension_13",))],
        [(0, 2, 69, ("extension_13",)), (2, 2, 66, ("extension_#11",))],
        [(0, 2, 67), (2, 2, 66, ("extension_13",))],
        [(0, 2, 67, ("extension_11",)), (2, 2, 74)],
        [(0, 2, 72, ("extension_11_over_dominant",)), (2, 2, 71)], [(0, 3, 72)],
    ]
    cs.append(Case("03_extensions", "Seventh chords with 9ths, 11ths, 13ths", ("seventh_chords", "extensions"), 100.0,
                   prog([(C, "maj7"), (A, "min7"), (D, "min7"), (G, "dom7")] * 2 + [(C, "maj7")]), bars(m3), seed=3,
                   notes_md="Cmaj7 Am7 Dm7 G7 (x2) + Cmaj7; melody alternates chord tones and 9/11/13/#11."))
    m4 = [
        [(0, 2, 72), (2, 2, 67)], [(0, 2, 69), (2, 2, 72)], [(0, 2, 71), (2, 2, 74)], [(0, 2, 64), (2, 2, 67)],
        [(0, 2, 73, ("clash_semitone_b9",)), (2, 2, 67)], [(0, 2, 68, ("wrong_third_minor_over_major",)), (2, 2, 72)],
        [(0, 2, 68, ("clash_semitone_b9",)), (2, 2, 74)], [(0, 2, 63, ("wrong_third_minor_over_major",)), (2, 2, 67)], [(0, 3, 72)],
    ]
    cs.append(Case("04_conflicts", "Held harmonic conflicts vs identical reference phrase", ("clashes", "incompatible_thirds", "paired_A_B"), 100.0,
                   prog(MAJOR_PROG), bars(m4, {i: ("pass_A",) for i in range(4)} | {i: ("pass_B",) for i in range(4, 8)}), seed=4,
                   notes_md="Pass B replaces the first note of each bar (held 2 beats) with a clash or wrong third; rhythm and accompaniment identical."))
    m5 = [
        [(0, 1, 64), (1, 0.5, 65, ("passing",)), (1.5, 1.5, 67), (3, 1, 72)],
        [(0, 1, 69), (1, 0.5, 70, ("passing",)), (1.5, 1.5, 72), (3, 1, 69)],
        [(0, 1, 71), (1, 0.5, 72, ("passing",)), (1.5, 1.5, 74), (3, 1, 71)],
        [(0, 1, 67), (1, 0.5, 66, ("neighbor",)), (1.5, 1.5, 67), (3, 1, 72)],
        [(0, 1, 64), (1, 0.5, 70, ("chromatic_leap",)), (1.5, 1.5, 67), (3, 1, 72)],
        [(0, 1, 69), (1, 0.5, 66, ("chromatic_leap",)), (1.5, 1.5, 72), (3, 1, 69)],
        [(0, 1, 71), (1, 0.5, 65, ("chromatic_leap",)), (1.5, 1.5, 74), (3, 1, 71)],
        [(0, 1, 67), (1, 0.5, 61, ("chromatic_leap",)), (1.5, 1.5, 67), (3, 1, 72)],
        [(0, 2, 69), (2, 2, 65, ("suspension_preparation",))],
        [(0, 1, 65, ("suspension",)), (1, 1, 64, ("suspension_resolution",)), (2, 2, 67)],
        [(0, 2, 71), (2, 1, 74), (3, 1, 72, ("anticipation",))],
        [(0, 2, 72, ("anticipation_target",)), (2, 2, 67)],
    ]
    cs.append(Case("05_passing_neighbor", "Passing/neighbor tones vs chromatic leaps (+ suspension, anticipation)",
                   ("passing", "neighbor", "suspension", "anticipation", "paired_A_B", "context_rules"), 100.0,
                   prog(MAJOR_PROG[:8] + [(F, "maj"), (C, "maj"), (G, "maj"), (C, "maj")]),
                   bars(m5, {i: ("pass_A",) for i in range(4)} | {i: ("pass_B",) for i in range(4, 8)}), seed=5,
                   notes_md="Pass A: embellishments of 0.24 s (8ths at 100 BPM) moving by step; pass B: same rhythm, chromatic notes reached by leap. "
                            "Bars 9-12: suspension (F prepared over F, re-articulated over C, resolves to E) and anticipation (C sung over G, repeated over C)."))
    m6 = [  # absolute beats: (start_beat, dur_beats, midi, labels)
        (0.5, 2.0, 67, ()), (3.75, 1.5, 64, ("begins_just_before_change",)), (6.0, 1.5, 69, ()),
        (8.1, 1.5, 74, ("begins_just_after_change",)), (10.0, 1.0, 71, ()), (11.0, 2.0, 71 + 0, ("spans_two_chords",)),
        (14.0, 1.0, 67, ()), (15.0, 2.0, 64, ("spans_two_chords",)), (18.0, 1.0, 72, ()), (19.0, 2.0, 65, ("spans_two_chords",)),
        (22.0, 1.5, 74, ()), (23.8, 1.4, 71, ("begins_just_before_change",)), (26.0, 1.5, 64, ()), (28.1, 2.0, 67, ("begins_just_after_change",)),
        (31.0, 2.5, 72, ()),
    ]
    mel6 = [Note(b, d, m, l) for b, d, m, l in m6]
    mel6[4] = Note(10.0, 1.0, 67, ())           # avoid repeated pitches around the spanning B (v1 would merge them)
    cs.append(Case("06_chord_changes", "Notes before, after and across chord changes", ("chord_change_timing", "duration_weighting"), 100.0,
                   prog([(C, "maj"), (F, "maj"), (G, "maj"), (C, "maj"), (F, "maj"), (G, "maj"), (C, "maj"), (G, "maj"), (C, "maj")]), mel6, seed=6,
                   notes_md="Notes start ~0.12 s before, ~0.06 s after, or straddle chord changes; tiers differ between the two chords."))
    ch7 = prog([(C, "maj"), (A, "min"), (F, "maj"), (G, "maj")] * 3 + [(C, "maj")])
    cs.append(Case("07_drumless_sections", "Drumless intro, drummed middle, drumless outro", ("beat_coverage", "drumless_intro_outro"), 100.0,
                   ch7, chord_tone_melody(ch7), drum_beats=(16.0, 36.0), seed=7,
                   notes_md="Drums only on bars 5-9 (9.6-21.6 s after the lead-in); harmony and melody throughout."))
    for bpm, nb, sid in ((70.0, 7, 81), (120.0, 12, 82), (180.0, 18, 83)):
        chs = prog([(C, "maj"), (A, "min"), (F, "maj"), (G, "maj")] * 5)[:nb - 1] + [Chord((nb - 1) * 4.0, 4.0, C, "maj")]
        cs.append(Case(f"08_tempo_{int(bpm)}", f"Tempo {int(bpm)} BPM", ("tempo", "beat_alignment", "tempo_octave"), bpm, chs,
                       chord_tone_melody(chs), seed=sid, notes_md=f"C Am F G at {int(bpm)} BPM, quarter/half-note chord tones."))
    for cents, sid in ((40.0, 91), (-40.0, 92)):
        cs.append(Case(f"09_tuning_{'plus' if cents > 0 else 'minus'}40", f"Global tuning {cents:+.0f} cents (vocal and accompaniment)",
                       ("tuning_offset", "pitch_class_consistency"), 100.0, prog(MAJOR_PROG), bars(MAJOR_MELODY), tuning_cents=cents, seed=sid,
                       notes_md="Test 01 material with every instrument and the voice offset by the same amount."))
    cs.append(Case("10a_a_cappella", "A cappella (no accompaniment)", ("no_accompaniment", "a_cappella_guard"), 100.0, prog(MAJOR_PROG),
                   bars(MAJOR_MELODY), accompaniment_gain=0.0, no_drums=True, seed=101, accompaniment_expectation="absent",
                   notes_md="Test 01 vocal alone; the chords in ground truth are the *intended* harmony, which is not sounded."))
    cs.append(Case("10b_weak_accompaniment", "Very weak accompaniment (-30 dB)", ("weak_accompaniment", "a_cappella_guard"), 100.0, prog(MAJOR_PROG),
                   bars(MAJOR_MELODY), accompaniment_gain=10 ** (-30 / 20), seed=102, accompaniment_expectation="quiet",
                   notes_md="Test 01 with other/bass/drums 30 dB below their normal level."))
    # ---- added for the tuning / accompaniment fix (2026-11-29)
    for db, cid, exp in ((-12, "11a_vocal_heavy_m12", "present"), (-20, "11b_vocal_heavy_m20", "quiet"), (-45, "11c_near_silent_m45", "absent")):
        cs.append(Case(cid, f"Accompaniment at {db} dB", ("accompaniment_level", "a_cappella_guard"), 100.0, prog(MAJOR_PROG), bars(MAJOR_MELODY),
                       accompaniment_gain=10 ** (db / 20), seed=110 + abs(db), accompaniment_expectation=exp,
                       notes_md=f"Test 01 with other/bass/drums {db} dB below their normal level."))
    cs.append(Case("11d_partial_accompaniment", "A cappella first 4 bars, band from bar 5", ("partial_accompaniment", "a_cappella_guard"), 100.0,
                   prog(MAJOR_PROG), bars(MAJOR_MELODY), accompaniment_span_beats=(16.0, 36.0), seed=114, accompaniment_expectation="partial",
                   notes_md="Bars 1-4 voice only (intended harmony not sounded); bars 5-9 full accompaniment."))
    cs.append(Case("11e_melody_doubling", "Accompaniment = piano doubling the melody (no chords)", ("melody_doubling", "ambiguous_reference"), 100.0,
                   prog(MAJOR_PROG), bars(MAJOR_MELODY), doubling_only=True, seed=115, accompaniment_expectation="ambiguous",
                   notes_md="`other` is a piano playing the vocal line in unison; drums present; no harmony is sounded."))
    for cid, src_mel, ch, bpm, cents, sid in (("12a_a_cappella_minor", m2, prog([(A, "min"), (D, "min"), (E, "maj"), (A, "min")] * 2 + [(A, "min")]), 100.0, 0.0, 121),
                                              ("12b_a_cappella_passing", m5, prog(MAJOR_PROG[:8] + [(F, "maj"), (C, "maj"), (G, "maj"), (C, "maj")]), 100.0, 0.0, 122),
                                              ("12d_a_cappella_plus40", MAJOR_MELODY, prog(MAJOR_PROG), 100.0, 40.0, 124)):
        cs.append(Case(cid, f"A cappella ({cid[3:]})", ("no_accompaniment", "a_cappella_guard", "tuning_fallback"), bpm, ch, bars(src_mel),
                       accompaniment_gain=0.0, no_drums=True, tuning_cents=cents, seed=sid, accompaniment_expectation="absent",
                       notes_md="Voice only; GT chords are the intended (unsounded) harmony." + (" Voice sung +40 c above A440." if cents else "")))
    ch12c = prog([(C, "maj"), (A, "min"), (F, "maj"), (G, "maj")] * 5)[:17] + [Chord(17 * 4.0, 4.0, C, "maj")]
    cs.append(Case("12c_a_cappella_fast", "A cappella (fast, 180 BPM)", ("no_accompaniment", "a_cappella_guard"), 180.0, ch12c, chord_tone_melody(ch12c),
                   accompaniment_gain=0.0, no_drums=True, seed=123, accompaniment_expectation="absent", notes_md="08_tempo_180 vocal alone."))
    for cents, cid, sid in ((45.0, "13a_tuning_plus45", 131), (-45.0, "13b_tuning_minus45", 132), (49.0, "13c_tuning_plus49", 133), (-49.0, "13d_tuning_minus49", 134)):
        cs.append(Case(cid, f"Global tuning {cents:+.0f} cents", ("tuning_offset", "tuning_boundary"), 100.0, prog(MAJOR_PROG), bars(MAJOR_MELODY),
                       tuning_cents=cents, seed=sid, notes_md="Test 01 material, everything offset by the same amount (near the +-50 c wrap)."))
    return cs


# ================================================================ ground truth (symbolic, from the score)


def tier_vector(root: int, quality: str) -> np.ndarray:
    import chord_vocabulary as CV
    v = np.zeros(12)
    v[(root + np.arange(12)) % 12] = CV.TIER_VALUES[np.array(CV.TABLE_B[quality])]
    return v


def tier_index(root: int, quality: str, pc: int) -> int:
    import chord_vocabulary as CV
    return int(CV.TABLE_B[quality][(pc - root) % 12])


def oracle_vec(chords: List[Dict], a: float, b: float) -> np.ndarray:
    """Duration-weighted Table B vector (12,) under the generated chords over [a, b]; NaN if no chord sounds."""
    num, den = np.zeros(12), 0.0
    for ch in chords:
        o = min(b, ch["end_s"]) - max(a, ch["start_s"])
        if o > 0:
            num += o * tier_vector(ch["root"], ch["quality"])
            den += o
    if den <= 0:
        mid = 0.5 * (a + b)
        near = min(chords, key=lambda c: min(abs(mid - c["start_s"]), abs(mid - c["end_s"])))
        if b - a <= 1e-9 and near["start_s"] <= mid <= near["end_s"]:
            return tier_vector(near["root"], near["quality"])
        return np.full(12, np.nan)
    return num / den


def annotate(gt: Dict) -> Dict:
    """Add the expected Table B relation of every intended note under the generated chords."""
    sounded = gt["accompaniment_gain"] > 0
    for n in gt["vocal_notes"]:
        parts = []
        for ch in gt["chords"]:
            o = min(n["end_s"], ch["end_s"]) - max(n["start_s"], ch["start_s"])
            if o > 0:
                t = tier_index(ch["root"], ch["quality"], n["pitch_class"])
                parts.append({"chord": ch["name"], "overlap_s": o, "interval": (n["pitch_class"] - ch["root"]) % 12, "tier": f"T{t + 1}",
                              "tier_value": float(S_TIER[t]), "category": TIER_CATEGORY[t]})
        tot = sum(p["overlap_s"] for p in parts)
        n["table_B_relation"] = parts
        n["expected_H_table_B"] = float(sum(p["overlap_s"] * p["tier_value"] for p in parts) / tot) if tot > 0 else None
        main = max(parts, key=lambda p: p["overlap_s"]) if parts else None
        n["category"] = (main["category"] if main and main["overlap_s"] >= 0.9 * tot else "spans_chords") if parts else "no_chord"
        span = gt.get("accompaniment_span_s")
        n["harmony_sounded"] = bool(sounded and not gt.get("doubling_only") and (span is None or n["start_s"] >= span[0] - 1e-9))
    gt["annotation_basis"] = ("Symbolic: chords and notes are the events used to synthesize the audio; the relation is the frozen "
                              "Table B tier of the note's pitch class under the generated chord (duration-weighted over chords). "
                              "'design_labels' record compositional intent (e.g. passing). Neither is a judgement of how good the note sounds.")
    return gt


S_TIER = (1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0)


# ================================================================ I/O


def write_wav(path: Path, y: np.ndarray) -> None:
    import soundfile as sf
    sf.write(str(path), y.astype(np.float32), S.SR, subtype="FLOAT")


def read_wav(path: Path) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    assert sr == S.SR, (path, sr)
    return y


def case_by_id() -> Dict[str, Case]:
    return {c.case_id: c for c in cases()}


def selected(args) -> List[Case]:
    cs = cases()
    return [c for c in cs if not args.cases or any(c.case_id.startswith(x) for x in args.cases)]


# ================================================================ generate / validate


def cmd_generate(args) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for c in selected(args):
        d = DATA / c.case_id
        gtp = d / "ground_truth.json"
        if gtp.exists() and not args.force:
            old = json.loads(gtp.read_text())
            if old.get("spec_sha256") == c.spec_hash() and all((d / f"{s}.wav").exists() for s in STEM_FILES):
                print(f"  {c.case_id}: up to date")
                continue
        d.mkdir(parents=True, exist_ok=True)
        r = S.render(c)
        for s_ in STEM_FILES:
            write_wav(d / f"{s_}.wav", r.stems[s_])
        gt = annotate(r.ground_truth)
        gt["files"] = {s_: f"{s_}.wav" for s_ in STEM_FILES}
        gtp.write_text(json.dumps(gt, indent=1))
        print(f"  {c.case_id}: {gt['duration_s']:.1f} s, {len(gt['vocal_notes'])} notes, {len(gt['chords'])} chords")


def cmd_validate(args) -> Dict:
    out = {}
    for c in selected(args):
        d = DATA / c.case_id
        gt = json.loads((d / "ground_truth.json").read_text())
        chk: Dict[str, Any] = {}
        st = {s_: read_wav(d / f"{s_}.wav") for s_ in STEM_FILES}
        n = gt["n_samples"]
        chk["spec_hash_matches_generator"] = gt["spec_sha256"] == c.spec_hash()
        chk["all_stems_same_length"] = all(v.size == n for v in st.values())
        summ = st["vocals"].astype(np.float64) + st["other"] + st["bass"] + st["drums"]
        chk["full_mix_minus_sum_max_abs"] = float(np.max(np.abs(st["full_mix"] - summ.astype(np.float32))))
        chk["full_mix_equals_sum"] = chk["full_mix_minus_sum_max_abs"] <= 1e-6
        chk["peak_full_mix"] = float(np.max(np.abs(st["full_mix"])))
        chk["no_clipping"] = chk["peak_full_mix"] < 1.0
        # intended content present: vocal energy at every note centre; accompaniment over every chord span
        def seg_rms(y, a, b):
            x = y[int(a * S.SR):int(b * S.SR)]
            return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size else 0.0
        vr = [seg_rms(st["vocals"], x["start_s"] + 0.25 * x["duration_s"], x["end_s"] - 0.25 * x["duration_s"]) for x in gt["vocal_notes"]]
        chk["vocal_present_at_every_note"] = bool(min(vr) > 1e-3)
        rests = []
        notes = sorted(gt["vocal_notes"], key=lambda x: x["start_s"])
        for a, b in zip(notes[:-1], notes[1:]):
            if b["start_s"] - a["end_s"] > 0.3:
                rests.append(seg_rms(st["vocals"], a["end_s"] + 0.1, b["start_s"] - 0.05))
        chk["vocal_silent_in_rests_max_rms"] = float(max(rests)) if rests else None
        span = gt.get("accompaniment_span_s")
        inside_chords = [ch for ch in gt["chords"] if span is None or (ch["start_s"] >= span[0] - 1e-9 and ch["end_s"] <= span[1] + 1e-9)]
        ar = [seg_rms(st["other"], ch["start_s"] + 0.1, ch["end_s"] - 0.1) for ch in inside_chords]
        chk["accompaniment_rms_min_over_chords"] = float(min(ar))
        g_ = gt["accompaniment_gain"]
        # expected level scales with the case's gain (normal ~0.05-0.07)
        chk["accompaniment_present_where_intended"] = bool(max(ar) == 0.0) if g_ == 0 else bool(min(ar) > 0.01 * g_)
        if span:
            chk["accompaniment_silent_outside_span"] = bool(seg_rms(st["other"], 0.0, max(span[0] - 0.05, 0.0)) == 0.0)
        if gt["drums_present_s"]:
            a, b = gt["drums_present_s"]
            if span:
                a = max(a, span[0])
            inside = seg_rms(st["drums"], a, b)
            outside = max(seg_rms(st["drums"], 0, max(a - 0.05, 0)), seg_rms(st["drums"], b + 0.4, gt["duration_s"]))
            chk["drums_only_in_intended_span"] = bool(inside > 1e-2 * gt["accompaniment_gain"] and outside < 1e-6)
        else:
            chk["drums_only_in_intended_span"] = bool(np.max(np.abs(st["drums"])) == 0.0)
        bt = np.array(gt["beat_times_s"])
        chk["beats_match_tempo"] = bool(np.allclose(np.diff(bt), 60.0 / gt["tempo_bpm"]))
        chs = gt["chords"]
        chk["chords_contiguous"] = all(abs(x["end_s"] - y["start_s"]) < 1e-9 for x, y in zip(chs[:-1], chs[1:]))
        chk["chord_pcs_consistent"] = all(sorted((x["root"] + iv) % 12 for iv in S.QUALITY_IV[x["quality"]]) == x["pitch_classes"] for x in chs)
        chk["notes_non_overlapping"] = all(a["end_s"] <= b["start_s"] + 1e-9 for a, b in zip(notes[:-1], notes[1:]))
        chk["notes_within_duration"] = all(0 <= x["start_s"] < x["end_s"] <= gt["duration_s"] for x in notes)
        chk["note_frequency_consistent"] = all(abs(x["frequency_hz"] - S.midi_hz(x["midi"] + x["detune_cents"] / 100, gt["tuning_offset_cents"])) < 1e-6 for x in notes)
        chk["no_adjacent_repeated_pitch_unless_intended"] = [x["index"] for a, x in zip(notes[:-1], notes[1:]) if a["midi"] == x["midi"]]
        re = annotate(json.loads(json.dumps(gt)))
        chk["table_B_relations_recomputed_equal"] = all(a["expected_H_table_B"] == b["expected_H_table_B"] for a, b in zip(re["vocal_notes"], gt["vocal_notes"]))
        chk["categories"] = {k: sum(1 for x in notes if x["category"] == k) for k in ("chord_tone", "extension", "tension", "clash", "spans_chords", "no_chord")}
        bools = [v for k, v in chk.items() if isinstance(v, bool)]
        chk["all_pass"] = all(bools)
        out[c.case_id] = chk
        print(f"  {c.case_id}: {'PASS' if chk['all_pass'] else 'FAIL'}  sum-diff {chk['full_mix_minus_sum_max_abs']:.1e} peak {chk['peak_full_mix']:.2f} {chk['categories']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ground_truth_validation.json").write_text(json.dumps(out, indent=1))
    return out


# ================================================================ backend runs


def _seed_all(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def _legacy_shaped(result: Dict) -> Dict:
    """The evaluation below predates the consolidation; give it the same per-note fields from the new response."""
    a1, ad = result["axis1"], result["audio_diagnostics"]
    hyps = (result.get("diagnostics") or {}).get("axis1_note_hypotheses") or [None] * len(result["notes"])
    notes = [{"index": n["id"], "start_s": n["start_s"], "end_s": n["end_s"], "pitch_class": n["pitch_class"],
              "harmonic_compatibility": n["axis1"]["harmonic_fit"], "reference_status": n["axis1"]["reference_status"],
              "context": None if n["axis1"]["context_rule"] is None and n["axis1"]["context_adjusted"] is None
              else {"rule": n["axis1"]["context_rule"], "adjusted": n["axis1"]["context_adjusted"]},
              "beat_extrapolated_share": n["axis1"]["beat_extrapolated_share"], "debug": h or {}}
             for n, h in zip(result["notes"], hyps)]
    summary = {"status": a1["status"], "harmonic_compatibility_index": a1["harmonic_fit_index"],
               "context_adjusted_index": a1["context_adjusted_index"], "rule_band_index": a1["rule_uncertainty_band"],
               "mean_chord_identity_spread": (a1.get("chord_identity_uncertainty") or {}).get("mean_spread"),
               "notes_scored": a1["notes_scored"], "notes_total": a1["notes_total"], "scored_note_time_share": a1["scored_note_coverage"],
               "harmonic_reference_coverage": a1.get("harmonic_reference_coverage"),
               "notes_context_lifted": a1.get("notes_context_lifted")}
    return {"axis1": {"summary": summary, "notes": notes, "diagnostics": {"beats": ad.get("beats")}}, "axis2": result["axis2"],
            "voiced_coverage": ad["voiced_coverage"]}


def run_case(c: Case, mode: str, force: bool) -> Dict:
    d = DATA / c.case_id
    rd = d / "runs" / RUNS[mode]
    if (rd / "run.json").exists() and not force:
        print(f"  {c.case_id} [{mode}]: cached")
        return json.loads((rd / "run.json").read_text())
    rd.mkdir(parents=True, exist_ok=True)
    import main
    from separation import Stems
    rec: Dict[str, Any] = {}
    orig = {k: getattr(main, k) for k in ("separate", "build_harmonic_context", "detect_pitch", "segment_notes", "extract_bass_track")}

    def rec_sep(path):
        s_ = orig["separate"](path)
        rec["stems"] = s_
        return s_

    def clean_sep(path):
        s_ = Stems(vocals=read_wav(d / "vocals.wav"), other=read_wav(d / "other.wav"), bass=read_wav(d / "bass.wav"),
                   percussive=read_wav(d / "drums.wav"), sample_rate=S.SR)
        rec["stems"] = s_
        return s_

    def rec_ctx(*a, **k):
        rec["ctx"] = orig["build_harmonic_context"](*a, **k)
        return rec["ctx"]

    def rec_pitch(*a, **k):
        rec["track"] = orig["detect_pitch"](*a, **k)
        return rec["track"]

    def rec_seg(*a, **k):
        rec["segments"] = orig["segment_notes"](*a, **k)
        return rec["segments"]

    def rec_bass(*a, **k):
        rec["bass"] = orig["extract_bass_track"](*a, **k)
        return rec["bass"]

    main.separate = clean_sep if mode == "clean" else rec_sep
    main.build_harmonic_context, main.detect_pitch, main.segment_notes = rec_ctx, rec_pitch, rec_seg
    main.extract_bass_track = rec_bass
    run: Dict[str, Any] = {"case_id": c.case_id, "mode": mode, "input": str((d / "full_mix.wav").relative_to(REPO))}
    try:
        _seed_all(0)
        t0 = time.perf_counter()
        try:
            result = main.run_analysis(str(d / "full_mix.wav"), with_report=False, include_diagnostics=True)
            run["error"] = None
        except ValueError as e:
            result, run["error"] = None, f"ValueError: {e}"
        run["runtime_s"] = time.perf_counter() - t0
        stems = rec["stems"]
        ctx, track = rec["ctx"], rec["track"]
        segs = rec.get("segments")
        if result is not None:
            result.get("diagnostics", {}).pop("axis2", None)         # per-note feature vectors: not needed here
        run["result"] = result
        run["metrics"] = _legacy_shaped(result) if result is not None else None
        run["segments"] = ([{k: s_[k] for k in ("start", "end", "target_note", "pitch_class", "duration_s", "voiced_duration_s",
                                                "core_median_cents", "n_voiced_frames")} for s_ in segs] if segs else None)
        acc = ctx.accompaniment or {}
        run["harmonic_reference"] = {"accompaniment_status": acc.get("status"), "accompaniment_trusted": bool(ctx.has_accompaniment),
                                     "accompaniment_reason": acc.get("reason"), "level_ratio_band": acc.get("level_ratio_band"),
                                     "chord_evidence_share": acc.get("chord_evidence_share"), "local_low_level_share": acc.get("local_low_level_share"),
                                     "tuning_source": ctx.tuning_source, "tuning_estimate_cents": float(ctx.tuning_estimate_semitones * 100.0),
                                     "tuning_used_cents": float(ctx.tuning_cents)}
        from bass import empty_track
        bt = rec.get("bass") or empty_track(ctx.tuning_semitones)
        band = ctx.accompaniment_band_energy if ctx.accompaniment_band_energy is not None else np.zeros(0)
        np.savez_compressed(rd / "context_and_pitch.npz", salience=ctx.salience, frame_times=ctx.frame_times, beat_times=ctx.beat_times,
                            tempo=np.float64(ctx.tempo_bpm), tuning=np.float64(ctx.tuning_semitones), has_acc=np.bool_(ctx.has_accompaniment),
                            pitch_time=track.time, pitch_f0=track.frequency, pitch_conf=track.confidence, coverage=np.float64(track.coverage),
                            bass_time=bt.time, bass_f0=bt.f0_hz, bass_prob=bt.voiced_prob, bass_pc=bt.pitch_class,
                            band_energy=np.asarray(band, float))
        if mode == "full":
            dd = d / "demucs"
            run["demucs_stems_identical_to_recorded"] = None
            if (dd / "vocals.wav").exists():
                run["demucs_stems_identical_to_recorded"] = bool(all(np.array_equal(read_wav(dd / f"{k_}.wav"), getattr(stems, a_))
                                                                     for k_, a_ in (("vocals", "vocals"), ("other", "other"), ("bass", "bass"), ("drums", "percussive"))))
            else:
                dd.mkdir(exist_ok=True)
                for k_ in ("vocals", "other", "bass"):
                    write_wav(dd / f"{k_}.wav", getattr(stems, k_))
                write_wav(dd / "drums.wav", stems.percussive)
            run["demucs_sample_rate"] = stems.sample_rate
            run["demucs_model"] = __import__("os").getenv("DEMUCS_MODEL", "htdemucs")
            run["demucs_device"] = __import__("os").getenv("DEMUCS_DEVICE") or __import__("separation")._pick_device()
    finally:
        for k, v in orig.items():
            setattr(main, k, v)
    (rd / "run.json").write_text(json.dumps(run, indent=0, allow_nan=False))
    print(f"  {c.case_id} [{mode}]: {run['runtime_s']:.1f} s, error={run['error']}", flush=True)
    return run


def cmd_run(args, mode: str) -> None:
    for c in selected(args):
        run_case(c, mode, args.force)


# ================================================================ evaluation


def match_notes(gt_notes: List[Dict], det: List[Dict]) -> Dict:
    """For each GT note: best-overlapping detected segment (>= 50% of the GT note), fragments, onset error."""
    res = []
    used = {}
    for g in gt_notes:
        ov = [(min(g["end_s"], s["end"]) - max(g["start_s"], s["start"]), j) for j, s in enumerate(det)]
        ov = [(o, j) for o, j in ov if o > 0]
        frag = sum(1 for o, j in ov if o >= 0.2 * (det[j]["end"] - det[j]["start"]))
        best = max(ov) if ov else (0.0, -1)
        ok = best[0] >= 0.5 * g["duration_s"]
        j = best[1] if ok else -1
        r = {"gt_index": g["index"], "det_index": j, "matched": ok, "fragments": frag}
        if ok:
            s = det[j]
            r.update({"pc_correct": s["pitch_class"] == g["pitch_class"], "midi_correct": s["target_note"] == g["midi"],
                      "onset_err_s": s["start"] - g["start_s"], "offset_err_s": s["end"] - g["end_s"],
                      "det_covers_gt_share": best[0] / g["duration_s"], "det_extends_beyond_s": (s["end"] - s["start"]) - best[0]})
            used.setdefault(j, []).append(g["index"])
        res.append(r)
    merged = {j: v for j, v in used.items() if len(v) > 1}
    det_matched = set()
    for j, s in enumerate(det):
        best = max((min(g["end_s"], s["end"]) - max(g["start_s"], s["start"]) for g in gt_notes), default=0.0)
        if best >= 0.5 * (s["end"] - s["start"]):
            det_matched.add(j)
    m = [r for r in res if r["matched"]]
    return {"per_gt": res, "recall": len(m) / max(len(gt_notes), 1), "precision": len(det_matched) / max(len(det), 1),
            "pc_accuracy_matched": float(np.mean([r["pc_correct"] for r in m])) if m else None,
            "midi_accuracy_matched": float(np.mean([r["midi_correct"] for r in m])) if m else None,
            "median_abs_onset_err_ms": float(np.median([abs(r["onset_err_s"]) for r in m]) * 1000) if m else None,
            "gt_notes_merged_into_one_segment": sum(len(v) for v in merged.values()), "n_gt": len(gt_notes), "n_detected": len(det)}


def beat_eval(gt: Dict, ctx: Dict) -> Dict:
    gb = np.array(gt["beat_times_s"])
    tb = np.asarray(ctx["beat_times"], float)
    tol = 0.07
    out: Dict[str, Any] = {"n_gt_beats": int(gb.size), "n_tracked": int(tb.size), "tempo_gt": gt["tempo_bpm"],
                           "tempo_reported": float(ctx["tempo"])}
    if tb.size >= 2:
        d_t = np.min(np.abs(tb[:, None] - gb[None, :]), axis=1)
        d_g = np.min(np.abs(gb[:, None] - tb[None, :]), axis=1)
        P, R = float(np.mean(d_t <= tol)), float(np.mean(d_g <= tol))
        mean_ibi = (tb[-1] - tb[0]) / (tb.size - 1)
        out.update({"precision_70ms": P, "recall_70ms": R, "f_70ms": 2 * P * R / (P + R) if P + R > 0 else 0.0,
                    "median_abs_err_ms_tracked": float(np.median(d_t) * 1000),
                    "tempo_mean_ibi": 60.0 / mean_ibi, "tempo_ratio_reported": float(ctx["tempo"]) / gt["tempo_bpm"],
                    "tempo_ratio_mean_ibi": (60.0 / mean_ibi) / gt["tempo_bpm"],
                    "tracked_span_s": [float(tb[0]), float(tb[-1])],
                    "gt_beats_inside_tracked_span_share": float(np.mean((gb >= tb[0] - tol) & (gb <= tb[-1] + tol)))})
        r = out["tempo_ratio_mean_ibi"]
        out["tempo_class"] = "correct" if abs(r - 1) < 0.04 else "half_time" if abs(r - 0.5) < 0.03 else "double_time" if abs(r - 2) < 0.08 else \
            "two_thirds" if abs(r - 2 / 3) < 0.03 else "three_halves" if abs(r - 1.5) < 0.05 else "other"
        # extrapolated grid (beat_segments) against true beats outside the tracked span
        from chord_evidence import beat_segments
        edges = beat_segments(np.asarray(ctx["frame_times"]), tb)
        inner = edges[1:-1]
        ext = inner[(inner < tb[0] - 1e-6) | (inner > tb[-1] + 1e-6)]
        ext = ext[(ext >= gb[0] - 0.3) & (ext <= gb[-1] + 0.3)]
        if ext.size:
            de = np.min(np.abs(ext[:, None] - gb[None, :]), axis=1)
            out["extrapolated_edges_in_music"] = int(ext.size)
            out["extrapolated_edges_within_70ms_share"] = float(np.mean(de <= tol))
            out["extrapolated_edges_median_err_ms"] = float(np.median(de) * 1000)
    else:
        out.update({"precision_70ms": None, "recall_70ms": 0.0, "f_70ms": 0.0, "tempo_class": "no_beats"})
    return out


def _bass(ctx: Dict):
    from bass import BassTrack
    if "bass_time" not in ctx:
        from bass import empty_track
        return empty_track(float(ctx["tuning"]))
    return BassTrack(np.asarray(ctx["bass_time"], float), np.asarray(ctx["bass_f0"], float), np.asarray(ctx["bass_prob"], float),
                     np.asarray(ctx["bass_pc"]).astype(int), float(ctx["tuning"]))


def chord_eval(gt: Dict, ctx: Dict, beat_times: np.ndarray) -> Dict:
    """Top interpretation per beat segment vs the generated chord (segment-time weighted, music span only)."""
    import axis1_chord as AX
    import chord_hmm as CH
    from bass import aggregate_longest
    from chord_evidence import beat_segments, segment_mean_chroma
    from chord_vocabulary import INTERP_NAMES, INTERPRETATIONS, QUALITIES
    t = np.asarray(ctx["frame_times"], float)
    edges = beat_segments(t, beat_times)
    v = segment_mean_chroma(np.asarray(ctx["salience"], float), t, edges)
    b, q = aggregate_longest(_bass(ctx), edges)
    band = ctx.get("band_energy")
    ci = CH.infer(v, b, q, silent=AX.silent_segments(band if band is not None and np.size(band) else None, t, edges))
    res = {"time": 0.0, "root": 0.0, "exact": 0.0, "jacc": 0.0, "status": {"SCORED": 0.0, "ABSTAINED": 0.0},
           "exact_reliable_bass": [0.0, 0.0], "exact_no_reliable_bass": [0.0, 0.0], "confusions": {}}
    for j in range(len(edges) - 1):
        a, bb = edges[j], edges[j + 1]
        best, bo = None, 0.0
        for ch in gt["chords"]:
            o = min(bb, ch["end_s"]) - max(a, ch["start_s"])
            if o > bo:
                best, bo = ch, o
        if best is None:
            continue
        w = bo
        res["time"] += w
        if ci.abstained[j]:
            res["status"]["ABSTAINED"] += w
            continue
        res["status"]["SCORED"] += w
        i = int(np.argmax(ci.weights[j]))
        qq, rr = INTERPRETATIONS[i]
        pset = {(rr + iv) % 12 for iv in QUALITIES[qq]}
        gset = set(best["pitch_classes"])
        ex = pset == gset
        res["root"] += w * (best["root"] == rr)
        res["exact"] += w * ex
        res["jacc"] += w * len(pset & gset) / len(pset | gset)
        key = "exact_reliable_bass" if ci.bass_q[j] >= AX.BASS_RELIABLE_Q else "exact_no_reliable_bass"
        res[key][0] += w * ex
        res[key][1] += w
        if not ex:
            cn = f"{best['name']} -> {INTERP_NAMES[i]}"
            res["confusions"][cn] = res["confusions"].get(cn, 0.0) + w
    T = res["time"]
    return {"music_time_s": T, "root_accuracy": res["root"] / T if T else None, "exact_set_agreement": res["exact"] / T if T else None,
            "jaccard": res["jacc"] / T if T else None, "status_time_share": {k: v / T for k, v in res["status"].items()} if T else None,
            "exact_with_reliable_bass": res["exact_reliable_bass"][0] / res["exact_reliable_bass"][1] if res["exact_reliable_bass"][1] else None,
            "exact_without_reliable_bass": res["exact_no_reliable_bass"][0] / res["exact_no_reliable_bass"][1] if res["exact_no_reliable_bass"][1] else None,
            "time_share_reliable_bass": res["exact_reliable_bass"][1] / max(res["status"]["SCORED"], 1e-9) if T else None,
            "top_confusions_s": dict(sorted(res["confusions"].items(), key=lambda kv: -kv[1])[:6])}


def shifted_gt(gt: Dict, shift: int) -> Dict:
    """GT with every chord and note pitch class moved by `shift` semitones (for a uniform grid relabelling)."""
    g = json.loads(json.dumps(gt))
    for ch in g["chords"]:
        ch["root"] = (ch["root"] + shift) % 12
        ch["pitch_classes"] = sorted((x + shift) % 12 for x in ch["pitch_classes"])
    return g


def sounded_gt(gt: Dict) -> Optional[Dict]:
    """GT restricted to where the intended harmony is actually sounded (None if nowhere)."""
    if gt["accompaniment_gain"] <= 0 or gt.get("doubling_only"):
        return None
    span = gt.get("accompaniment_span_s")
    if not span:
        return gt
    g = json.loads(json.dumps(gt))
    g["chords"] = [dict(ch, start_s=max(ch["start_s"], span[0]), end_s=min(ch["end_s"], span[1]))
                   for ch in gt["chords"] if min(ch["end_s"], span[1]) > max(ch["start_s"], span[0])]
    return g


def evaluate_run(c: Case, gt: Dict, run: Dict, run_dir: Optional[str] = None) -> Dict:
    import axis1_chord as AX
    rd = DATA / c.case_id / "runs" / (run_dir or run["mode"])
    z = np.load(rd / "context_and_pitch.npz")
    ctx = {k: z[k] for k in z.files}
    ev: Dict[str, Any] = {"mode": run["mode"], "error": run["error"], "runtime_s": run["runtime_s"]}
    ev["beats"] = beat_eval(gt, ctx)
    ev["has_accompaniment"] = bool(ctx["has_acc"])
    ev["tuning_cents_estimated"] = float(ctx["tuning"]) * 100.0          # the tuning USED (after any fallback)
    ev["tuning_cents_error"] = ev["tuning_cents_estimated"] - gt["tuning_offset_cents"]
    ref = run.get("harmonic_reference")
    exp = gt.get("accompaniment_expectation", "present")
    ev["reference"] = {"expectation": exp, "trusted": bool(ctx["has_acc"]),
                       "status": ref["accompaniment_status"], "level_ratio_band": ref["level_ratio_band"],
                       "chord_evidence_share": ref["chord_evidence_share"], "local_low_level_share": ref["local_low_level_share"],
                       "tuning_source": ref["tuning_source"], "tuning_estimate_cents": ref["tuning_estimate_cents"],
                       "decision_matches_expectation": (bool(ctx["has_acc"]) if exp in ("present", "quiet", "partial") else
                                                        (not bool(ctx["has_acc"])) if exp == "absent" else None)}
    sgt = sounded_gt(gt)
    sounded = sgt is not None
    ev["chords_tracked_beats"] = chord_eval(sgt, ctx, ctx["beat_times"]) if sounded else None
    ev["chords_true_beats"] = chord_eval(sgt, ctx, np.array(gt["beat_times_s"])) if sounded else None
    if run["metrics"] is None:
        ev["notes"] = {"recall": 0.0, "n_detected": 0}
        return ev
    segs = run["segments"]
    det = sorted(segs, key=lambda s: s["start"])
    gtn = gt["vocal_notes"]
    mt = match_notes(gtn, det)
    ev["notes"] = {k: v for k, v in mt.items() if k != "per_gt"}
    diffs = [(det[r["det_index"]]["pitch_class"] - gtn[r["gt_index"]]["pitch_class"]) % 12 for r in mt["per_gt"] if r["matched"]]
    shift = int(np.bincount(diffs, minlength=12).argmax()) if diffs else 0
    shift = shift - 12 if shift > 6 else shift
    ev["global_pitch_class_shift"] = shift          # non-zero if the tuning estimate wrapped (+-50 c): vocal AND chroma relabelled
    if shift:
        ev["notes"]["pc_accuracy_after_shift"] = float(np.mean([((det[r["det_index"]]["pitch_class"] - shift) % 12) == gtn[r["gt_index"]]["pitch_class"]
                                                                for r in mt["per_gt"] if r["matched"]]))
        if sounded:
            ev["chords_tracked_beats_after_shift"] = chord_eval(shifted_gt(sgt, shift), ctx, ctx["beat_times"])
        gt_or = shifted_gt(sgt, shift) if sounded else None
    else:
        gt_or = sgt
    m = run["metrics"]
    cv = m["axis1"]
    ev["axis1_summary"] = {k: cv["summary"].get(k) for k in ("status", "harmonic_compatibility_index", "context_adjusted_index", "rule_band_index",
                                                         "mean_chord_identity_spread", "notes_scored", "notes_total", "scored_note_time_share",
                                                         "harmonic_reference_coverage", "notes_context_lifted")}
    ev["axis1_diag_beats"] = cv["diagnostics"].get("beats")
    a2 = m["axis2"]
    ev["axis2"] = {k: a2.get(k) for k in ("status", "notes_scored", "mean_absolute_predicted_deviation_cents",
                                          "median_absolute_predicted_deviation_cents", "mean_signed_predicted_deviation_cents",
                                          "intonation_index", "applicability_warnings")}
    ev["axis2"]["raw_median_abs_cents"] = (a2.get("raw_target_deviation") or {}).get("median_abs_cents")
    ev["axis2"]["voiced_coverage"] = m["voiced_coverage"]
    ev["segmentation"] = {"note_span_total_s": float(sum(s_["duration_s"] for s_ in run["segments"])),
                          "voiced_note_total_s": float(sum(s_["voiced_duration_s"] for s_ in run["segments"]))}
    # per detected note: backend H vs oracle (generated chords, detected timing and pc)
    notes = {x["index"]: x for x in cv["notes"]}
    ordered = [notes[i] for i in range(len(segs))]
    st = np.array([x["start_s"] for x in ordered])
    en = np.array([x["end_s"] for x in ordered])
    H = np.array([np.nan if x["harmonic_compatibility"] is None else x["harmonic_compatibility"] for x in ordered])
    Hctx = np.array([np.nan if (x["context"] is None or x["context"]["adjusted"] is None) else x["context"]["adjusted"] for x in ordered])
    pcs = np.array([x["pitch_class"] for x in ordered])
    midi = np.array([int(s["target_note"]) for s in segs])
    dur = en - st
    O = np.array([oracle_vec(gt_or["chords"], a, b) for a, b in zip(st, en)]) if sounded and len(st) else np.full((len(st), 12), np.nan)
    Osung = O[np.arange(len(st)), pcs] if len(st) else np.zeros(0)
    ok = np.isfinite(H) & np.isfinite(Osung)
    err = H - Osung
    def wmean(x, w):
        k = np.isfinite(x)
        return float(np.sum(x[k] * w[k]) / np.sum(w[k])) if k.any() and np.sum(w[k]) > 0 else None
    comp = {"notes_compared": int(ok.sum()),
            "mae_vs_oracle": float(np.mean(np.abs(err[ok]))) if ok.any() else None,
            "mean_signed_vs_oracle": float(np.mean(err[ok])) if ok.any() else None,
            "share_abs_err_gt_0.1": float(np.mean(np.abs(err[ok]) > 0.1)) if ok.any() else None,
            "share_abs_err_ge_1_3": float(np.mean(np.abs(err[ok]) >= 1 / 3 - 1e-9)) if ok.any() else None,
            "backend_index": cv["summary"]["harmonic_compatibility_index"],
            "oracle_index_detected_notes": wmean(np.where(np.isfinite(H), Osung, np.nan), dur) if sounded else None,
            "intended_index_gt_notes": wmean(np.array([x["expected_H_table_B"] if x["expected_H_table_B"] is not None else np.nan for x in gtn]),
                                             np.array([x["duration_s"] for x in gtn])) if sounded else None}
    # oracle context with the same rules on the oracle H
    if sounded and len(st):
        prev, nxt = AX.melodic_neighbours(st, en)
        Oaf = np.array([oracle_vec(gt_or["chords"], b, b + AX.CTX_AFTER_WINDOW_S) for b in en])
        codes_o = AX.context_codes(midi, dur, prev, nxt, O, Oaf, AX.ContextConfig())
        oc = codes_o[np.arange(len(st)), pcs]
        Octx = np.where(oc > 0, np.maximum(Osung, 2 / 3), Osung)
        comp["oracle_context_adjusted_index"] = wmean(np.where(np.isfinite(H), Octx, np.nan), dur)
        comp["context_adjusted_index"] = cv["summary"]["context_adjusted_index"]
    ev["compatibility"] = comp
    # per GT note outcome
    per = []
    for r, g in zip(mt["per_gt"], gtn):
        j = r["det_index"]
        row = {"gt_index": g["index"], "pitch": g["pitch_name"], "start_s": round(g["start_s"], 3), "category": g["category"],
               "labels": g["design_labels"], "expected_H": g["expected_H_table_B"] if g.get("harmony_sounded", True) else None,
               "harmony_sounded": g.get("harmony_sounded", True), "matched": r["matched"], "fragments": r["fragments"]}
        if r["matched"]:
            seg = det[j]
            k = segs.index(seg)
            x = ordered[k]
            row.update({"det_pitch_class_correct": r["pc_correct"], "det_midi": seg["target_note"], "H": x["harmonic_compatibility"],
                        "oracle_H_det": None if not np.isfinite(Osung[k]) else float(Osung[k]),
                        "context_rule": (x["context"] or {}).get("rule"), "H_ctx": (x["context"] or {}).get("adjusted"),
                        "status": x["reference_status"],
                        "det_start_s": round(seg["start"], 3), "det_end_s": round(seg["end"], 3),
                        "top_chord": (x.get("debug", {}).get("top_interpretations") or [{}])[0].get("chord"),
                        "beat_extrapolated_share": x["beat_extrapolated_share"]})
        per.append(row)
    ev["per_gt_note"] = per
    uns = [p for p in per if not p["harmony_sounded"] and p["matched"]]
    sc = [p for p in uns if p.get("H") is not None]
    ev["scored_without_sounded_harmony"] = {"matched_notes_without_harmony": len(uns), "scored": len(sc),
                                            "mean_H": float(np.mean([p["H"] for p in sc])) if sc else None}
    # by intended category
    cat = {}
    for k_ in ("chord_tone", "extension", "tension", "clash", "spans_chords"):
        rows = [p for p in per if p["category"] == k_ and p["matched"] and p.get("H") is not None and p["harmony_sounded"]]
        if rows:
            cat[k_] = {"n": len(rows), "mean_H": float(np.mean([p["H"] for p in rows])), "mean_expected": float(np.mean([p["expected_H"] for p in rows])),
                       "mean_H_ctx": float(np.mean([p["H_ctx"] for p in rows if p["H_ctx"] is not None])) if any(p["H_ctx"] is not None for p in rows) else None}
    ev["by_category"] = cat
    # paired A/B
    a_rows = [p for p in per if "pass_A" in p["labels"]]
    b_rows = [p for p in per if "pass_B" in p["labels"]]
    if a_rows and len(a_rows) == len(b_rows):
        changed = [(x, y) for x, y in zip(a_rows, b_rows) if gtn[x["gt_index"]]["midi"] != gtn[y["gt_index"]]["midi"]]
        def mean(rows, key):
            v = [r.get(key) for r in rows if r.get(key) is not None]
            return float(np.mean(v)) if v else None
        ev["paired_A_B"] = {"changed_pairs": len(changed),
                            "A_changed_mean_H": mean([x for x, _ in changed], "H"), "B_changed_mean_H": mean([y for _, y in changed], "H"),
                            "A_changed_mean_H_ctx": mean([x for x, _ in changed], "H_ctx"), "B_changed_mean_H_ctx": mean([y for _, y in changed], "H_ctx"),
                            "A_changed_expected": mean([x for x, _ in changed], "expected_H"), "B_changed_expected": mean([y for _, y in changed], "expected_H"),
                            "pairs_B_lower_than_A": int(sum(1 for x, y in changed if x.get("H") is not None and y.get("H") is not None and y["H"] < x["H"] - 1e-9)),
                            "pairs_B_lower_ctx": int(sum(1 for x, y in changed if x.get("H_ctx") is not None and y.get("H_ctx") is not None and y["H_ctx"] < x["H_ctx"] - 1e-9))}
    # context structures
    ctxrows = [p for p in per if set(p["labels"]) & {"passing", "neighbor", "chromatic_leap", "suspension", "anticipation"}]
    if ctxrows:
        ev["context_structures"] = [{k: p.get(k) for k in ("pitch", "labels", "expected_H", "matched", "det_midi", "H", "context_rule", "H_ctx", "det_start_s", "det_end_s")} for p in ctxrows]
    return ev


def attribute(gt: Dict, ev_full: Dict, ev_clean: Optional[Dict], ctx_full: Dict, case_id: str) -> List[Dict]:
    """Cause of poor full-pipeline outcomes for notes the Table B oracle scores >= 2/3 (and for unmatched notes)."""
    import axis1_chord as AX
    out = []
    if not ev_full.get("per_gt_note"):
        return out
    clean = {p["gt_index"]: p for p in (ev_clean or {}).get("per_gt_note", [])}
    t = np.asarray(ctx_full["pitch_time"])
    f0 = np.asarray(ctx_full["pitch_f0"])
    if gt["accompaniment_gain"] <= 0:
        return out                                # a cappella: no harmonic reference exists, abstention is correct
    for p in ev_full["per_gt_note"]:
        g = gt["vocal_notes"][p["gt_index"]]
        exp = p["expected_H"]
        if exp is None or exp < 2 / 3 - 1e-9:
            continue
        if not p.get("harmony_sounded", True):
            continue
        if p.get("status") == "NO_HARMONIC_REFERENCE":
            out.append({"case": case_id, "gt_index": p["gt_index"], "pitch": p["pitch"], "start_s": p["start_s"], "expected_H": exp,
                        "H": None, "matched": p["matched"], "cause": "guard_abstention_no_harmonic_reference"})
            continue
        poor = (not p["matched"]) or (not p.get("det_pitch_class_correct")) or p.get("H") is None or p["H"] < exp - 0.25
        if not poor:
            continue
        cpl = clean.get(p["gt_index"], {})
        clean_ok = bool(cpl.get("matched") and cpl.get("det_pitch_class_correct") and cpl.get("H") is not None and cpl["H"] >= exp - 0.25)
        if not p["matched"] or not p.get("det_pitch_class_correct"):
            mk = (t >= g["start_s"] + 0.2 * g["duration_s"]) & (t <= g["end_s"] - 0.2 * g["duration_s"])
            fv = f0[mk]
            voiced = np.isfinite(fv)
            frame_ok = False
            if voiced.mean() >= 0.5 if voiced.size else False:
                mid = 69 + 12 * np.log2(fv[voiced] / 440.0) - gt["tuning_offset_cents"] / 100.0
                frame_ok = int(np.round(np.median(mid))) % 12 == g["pitch_class"]
            if clean and cpl.get("matched") and cpl.get("det_pitch_class_correct") and ev_full["mode"] == "full":
                cause = "stem_separation_vocal" if not frame_ok else "note_segmentation"
            else:
                cause = "note_segmentation" if frame_ok else "vocal_pitch_tracking"
        elif p.get("oracle_H_det") is not None and p["oracle_H_det"] < exp - 0.25:
            cause = "note_segmentation"           # detected boundaries put the note over another chord
        else:
            cause = "chord_recognition"
            if ev_full["mode"] == "full" and clean_ok:
                cause = "stem_separation_accompaniment"
        out.append({"case": case_id, "gt_index": p["gt_index"], "pitch": p["pitch"], "start_s": p["start_s"], "expected_H": exp,
                    "H": p.get("H"), "oracle_H_det": p.get("oracle_H_det"), "matched": p["matched"], "top_chord": p.get("top_chord"),
                    "clean_H": cpl.get("H"), "cause": cause})
    return out


def beat_cause(ev: Dict, rows: List[Dict], gt: Dict, ctx: Dict, run: Dict) -> None:
    """Re-label chord-recognition failures as beat-tracking errors when true beats would have fixed them."""
    import axis1_chord as AX
    if not rows or run["metrics"] is None:
        return
    segs = run["segments"]
    out = AX.score_harmonic_fit(segs, ctx["salience"], ctx["frame_times"], np.array(gt["beat_times_s"]), _bass(ctx),
                                has_accompaniment=bool(ctx["has_acc"]), accompaniment_band_energy=ctx.get("band_energy"))
    byidx = {x["index"]: x for x in out["notes"]}
    det = sorted(segs, key=lambda s: s["start"])
    for r in rows:
        if r["cause"] not in ("chord_recognition", "stem_separation_accompaniment"):
            continue
        p = next(p for p in ev["per_gt_note"] if p["gt_index"] == r["gt_index"])
        seg = next(s for s in segs if abs(s["start"] - p["det_start_s"]) < 1e-3)
        h = byidx[segs.index(seg)]["harmonic_compatibility"]
        r["H_with_true_beats"] = h
        if h is not None and h >= r["expected_H"] - 0.25 and r["cause"] == "chord_recognition":
            r["cause"] = "beat_tracking"


def separation_eval(c: Case, gt: Dict) -> Optional[Dict]:
    d = DATA / c.case_id
    if not (d / "demucs" / "vocals.wav").exists():
        return None
    res = {}
    clean = {k: read_wav(d / f"{k}.wav").astype(np.float64) for k in ("vocals", "other", "bass", "drums")}
    est = {k: read_wav(d / "demucs" / f"{k}.wav").astype(np.float64) for k in ("vocals", "other", "bass", "drums")}
    for k in clean:
        s, e = clean[k], est[k][: clean[k].size]
        es = np.sum(s ** 2)
        res[f"{k}_sdr_db"] = float(10 * np.log10(es / max(np.sum((s - e) ** 2), 1e-20))) if es > 1e-12 else None
        res[f"{k}_estimate_rms"] = float(np.sqrt(np.mean(e ** 2)))
        res[f"{k}_clean_rms"] = float(np.sqrt(np.mean(s ** 2)))
    v = clean["vocals"]
    acc = clean["other"] + clean["bass"]
    vv = np.sum(v ** 2)
    res["vocal_gain_in_other_estimate"] = float(np.dot(est["other"][: v.size], v) / vv) if vv > 0 else None
    res["vocal_gain_in_vocal_estimate"] = float(np.dot(est["vocals"][: v.size], v) / vv) if vv > 0 else None
    aa = np.sum(clean["other"] ** 2)
    res["other_gain_in_vocal_estimate"] = float(np.dot(est["vocals"][: v.size], clean["other"]) / aa) if aa > 1e-12 else None
    res["other_gain_in_other_estimate"] = float(np.dot(est["other"][: v.size], clean["other"]) / aa) if aa > 1e-12 else None
    # chroma similarity of the other stem (backend CENS from each run)
    try:
        zc = np.load(d / "runs" / "clean" / "context_and_pitch.npz")
        zf = np.load(d / "runs" / "full" / "context_and_pitch.npz")
        a, b = zc["salience"], zf["salience"]
        n = min(a.shape[1], b.shape[1])
        num = np.sum(a[:, :n] * b[:, :n], axis=0)
        den = np.linalg.norm(a[:, :n], axis=0) * np.linalg.norm(b[:, :n], axis=0)
        okk = den > 1e-9
        res["other_cens_cosine_clean_vs_demucs_mean"] = float(np.mean(num[okk] / den[okk])) if okk.any() else None
    except FileNotFoundError:
        pass
    return res


def compare_with_previous(agg: Dict) -> Dict:
    """Side by side with the 2026-11-29 consolidated results (chord_v1 weights, same segmentation and Axis 2)."""
    if not PREVIOUS_RESULTS.exists():
        return {"available": False}
    prev = json.loads(PREVIOUS_RESULTS.read_text())["aggregate"]
    keys = ("note_recall", "note_precision", "pc_accuracy", "beat_f_70ms", "chord_root_accuracy", "chord_exact", "chord_jaccard",
            "compat_mae_vs_oracle", "compat_share_err_gt_0.1")
    out = {"previous_source": str(PREVIOUS_RESULTS.relative_to(REPO))}
    for mode in ("clean", "full"):
        old_mode, new_mode = PREVIOUS_RUNS[mode], RUNS[mode]
        if old_mode not in prev or new_mode not in agg:
            continue
        p, n = prev[old_mode], agg[new_mode]
        out[mode] = {k: {"previous_chord_v1": (p.get(k) or {}).get("mean"), "final_chord_v2": (n.get(k) or {}).get("mean")} for k in keys}
        out[mode]["pooled_by_category"] = {k: {"previous_mean_H": v["mean_H"], "final_mean_H": n["pooled_by_category"].get(k, {}).get("mean_H"),
                                               "previous_n": v["n"], "final_n": n["pooled_by_category"].get(k, {}).get("n")}
                                           for k, v in p.get("pooled_by_category", {}).items()}
        out[mode]["reference_decision_errors"] = {"previous": p.get("reference_decision_errors"), "final": n.get("reference_decision_errors")}
        out[mode]["attribution_counts"] = {"previous": p.get("attribution_counts"), "final": n.get("attribution_counts")}
    return out


def cmd_compare(args) -> Dict:
    OUT.mkdir(parents=True, exist_ok=True)
    RUN_KEYS = [RUNS["clean"], RUNS["full"]]
    allres: Dict[str, Any] = {"cases": {}, "attribution": {k: [] for k in RUN_KEYS}}
    for c in selected(args):
        d = DATA / c.case_id
        gt = json.loads((d / "ground_truth.json").read_text())
        cr: Dict[str, Any] = {"title": c.title, "tests": list(c.tests), "duration_s": gt["duration_s"], "n_gt_notes": len(gt["vocal_notes"])}
        evs = {}
        for mode in RUN_KEYS:
            rp = d / "runs" / mode / "run.json"
            if not rp.exists():
                cr[mode] = {"executed": False}
                continue
            run = json.loads(rp.read_text())
            evs[mode] = evaluate_run(c, gt, run, mode)
            cr[mode] = {"executed": True, **evs[mode]}
        for mode in RUN_KEYS:
            if mode not in evs:
                continue
            z = np.load(d / "runs" / mode / "context_and_pitch.npz")
            ctx = {k: z[k] for k in z.files}
            rows = attribute(gt, evs[mode], evs.get(mode.replace("full", "clean")) if mode == RUNS["full"] else None, ctx, c.case_id)
            beat_cause(evs[mode], rows, gt, ctx, json.loads((d / "runs" / mode / "run.json").read_text()))
            allres["attribution"][mode] += rows
            cr[mode]["poor_outcomes"] = len(rows)
        cr["separation"] = separation_eval(c, gt)
        ck, fk = RUNS["clean"], RUNS["full"]
        if ck in evs and fk in evs and evs[ck].get("per_gt_note") and evs[fk].get("per_gt_note"):
            pc = {p["gt_index"]: p for p in evs[ck]["per_gt_note"]}
            dh = [abs(p["H"] - pc[p["gt_index"]]["H"]) for p in evs[fk]["per_gt_note"]
                  if p.get("H") is not None and pc.get(p["gt_index"], {}).get("H") is not None]
            cr["clean_vs_full"] = {"gt_notes_with_both": len(dh), "mean_abs_H_diff": float(np.mean(dh)) if dh else None,
                                   "share_abs_H_diff_gt_0.1": float(np.mean(np.array(dh) > 0.1)) if dh else None}
        allres["cases"][c.case_id] = cr
    # aggregates
    agg = {}
    for mode in RUN_KEYS:
        E = [cr[mode] for cr in allres["cases"].values() if cr.get(mode, {}).get("executed")]
        def col(path):
            vals = []
            for e in E:
                x = e
                for p in path:
                    x = x.get(p) if isinstance(x, dict) else None
                    if x is None:
                        break
                if isinstance(x, (int, float)) and not isinstance(x, bool):
                    vals.append(float(x))
            return {"n": len(vals), "mean": float(np.mean(vals)) if vals else None, "min": float(np.min(vals)) if vals else None,
                    "max": float(np.max(vals)) if vals else None}
        agg[mode] = {"cases_executed": len(E),
                     "beat_f_70ms": col(("beats", "f_70ms")), "note_recall": col(("notes", "recall")), "note_precision": col(("notes", "precision")),
                     "pc_accuracy": col(("notes", "pc_accuracy_matched")),
                     "chord_root_accuracy": col(("chords_tracked_beats", "root_accuracy")), "chord_exact": col(("chords_tracked_beats", "exact_set_agreement")),
                     "chord_jaccard": col(("chords_tracked_beats", "jaccard")),
                     "chord_exact_true_beats": col(("chords_true_beats", "exact_set_agreement")),
                     "compat_mae_vs_oracle": col(("compatibility", "mae_vs_oracle")),
                     "compat_share_err_gt_0.1": col(("compatibility", "share_abs_err_gt_0.1")),
                     "tuning_abs_err_cents": {"values": [abs(e["tuning_cents_error"]) for e in E]},
                     "axis2_mean_abs_predicted_cents": col(("axis2", "mean_absolute_predicted_deviation_cents")),
                     "axis2_raw_median_abs_cents": col(("axis2", "raw_median_abs_cents")),
                     "note_span_total_s": col(("segmentation", "note_span_total_s")),
                     "voiced_note_total_s": col(("segmentation", "voiced_note_total_s")),
                     "attribution_counts": {k: sum(1 for r in allres["attribution"][mode] if r["cause"] == k)
                                            for k in sorted({r["cause"] for r in allres["attribution"][mode]})}}
        # pooled category means
        pool: Dict[str, List] = {}
        for e in E:
            for p in e.get("per_gt_note", []):
                if p["matched"] and p.get("H") is not None and p.get("harmony_sounded", True) and p.get("expected_H") is not None:
                    pool.setdefault(p["category"], []).append((p["H"], p.get("H_ctx"), p.get("expected_H")))
        agg[mode]["pooled_by_category"] = {k: {"n": len(v), "mean_H": float(np.mean([x[0] for x in v])), "mean_expected": float(np.mean([x[2] for x in v])),
                                               "mean_H_ctx": float(np.mean([x[1] for x in v if x[1] is not None])) if any(x[1] is not None for x in v) else None}
                                           for k, v in pool.items()}
        decisions = {cid: {"expectation": cr[mode]["reference"]["expectation"], "status": cr[mode]["reference"]["status"],
                           "trusted": cr[mode]["reference"]["trusted"], "matches": cr[mode]["reference"]["decision_matches_expectation"],
                           "level": cr[mode]["reference"]["level_ratio_band"], "chord_share": cr[mode]["reference"]["chord_evidence_share"]}
                     for cid, cr in allres["cases"].items() if cr.get(mode, {}).get("executed")}
        agg[mode]["reference_decisions"] = decisions
        agg[mode]["reference_decision_errors"] = sorted(k for k, v in decisions.items() if v["matches"] is False)
        agg[mode]["notes_scored_without_sounded_harmony"] = sum(
            cr[mode].get("scored_without_sounded_harmony", {}).get("scored", 0) for cr in allres["cases"].values() if cr.get(mode, {}).get("executed"))
    allres["aggregate"] = agg
    allres["comparison_with_previous"] = compare_with_previous(agg)
    dumps = lambda o: json.dumps(o, indent=1, allow_nan=False, default=lambda x: x.item() if hasattr(x, "item") else str(x))  # noqa: E731
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "results.json").write_text(dumps(allres))                      # per-note detail, Git-ignored
    (OUT / "results_summary.json").write_text(dumps({"aggregate": agg, "comparison_with_previous": allres["comparison_with_previous"],
                                                     "full_results": str((ARCHIVE / "results.json").relative_to(REPO))}))
    print(json.dumps(agg, indent=1, default=str)[:6000])
    return allres


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("generate", "validate", "clean", "full", "compare", "all"))
    ap.add_argument("--force", action="store_true", help="regenerate / rerun even if outputs are current")
    ap.add_argument("--cases", nargs="*", help="case-id prefixes (default: all)")
    ap.add_argument("--out", type=Path, default=OUT, help="directory for results.json / validation JSON")
    args = ap.parse_args()
    OUT = args.out
    if args.command in ("generate", "all"):
        cmd_generate(args)
    if args.command in ("validate", "all"):
        cmd_validate(args)
    if args.command in ("clean", "all"):
        cmd_run(args, "clean")
    if args.command in ("full", "all"):
        cmd_run(args, "full")
    if args.command in ("compare", "all"):
        cmd_compare(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
