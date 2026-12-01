"""
Axis 1 -- harmonic fit. The only Axis 1 algorithm in the backend; method id "chord_v2".

Are the notes the singer chose harmonically compatible with the accompaniment at the time they are sung?

  chord inference  chord_hmm.py: cosine fit of the beat-segment CENS of `other` to 132 root-and-quality
                   interpretations + pYIN bass evidence from the bass stem (bass.py) + forward-backward
                   marginals with learned rotation-invariant transitions (configuration F_pyin at the
                   intermediate operating point, docs/research/bass-aware-chord-inference/)
  compatibility    each interpretation's own Table B row (chord_vocabulary.py); per segment
                   H_t(n) = sum_i w_t(i) compat(n, chord_i), computed WITHOUT looking at any vocal note
  notes            overlap-weighted mean of H over the segments a note spans, read at its pitch class
  context          experiment 6/7 rules D: PASSING, exact-return NEIGHBOR, prepared SUSPENSION, same-pitch
                   ANTICIPATION (0.35 s limit), reported separately as the context-adjusted value
  uncertainty      model C rule band (sum_i w_i band_i, contains the point value by construction) and the
                   chord-identity spread over interpretations with weight >= 0.1, never folded into one number

The note score is the *expected ordinal tier* of the sung pitch class (T1 chord tone 1, T2 stable extension
2/3, T3 tension 1/3, T4 clash 0). It is a theory-derived ordinal index, NOT a validated percentage and NOT a
perceptual judgement. Chord identity is estimated from the accompaniment only; the vocal pitch never decides
which chord is present, so the score cannot search for a chord that makes the sung note fit.

Replaced on 2026-12-01: chord_v1 (Pearson excess-fit weights over 112 sets, gamma gate, tau = 0.02
low-evidence softmax); recoverable at revision dcdc67e8. Nothing here imports from ml/ or reads data/.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import chord_hmm as CH
from bass import (BASS_FMAX_HZ, BASS_FMIN_HZ, BASS_FRAME, BASS_HOP, BASS_SR, BASS_VOICED_PROB_MIN, BassTrack,
                  aggregate_longest)
from chord_evidence import GAMMA, KAPPA, beat_segments, excess_fit, segment_mean_chroma
from chord_vocabulary import (INTERP_NAMES, INTERPRETATIONS, NI, PC_NAMES, QUALITIES, ROOT, SETS, TIER_VALUES)

METHOD_ID = "chord_v2"
METHOD_VERSION = "2.0.0-provisional"

STATUS_SCORED = "SCORED"
STATUS_INSUFF = "INSUFFICIENT"                 # every overlapped segment has uninformative chroma
STATUS_NO_REFERENCE = "NO_HARMONIC_REFERENCE"  # no trusted accompaniment, or no local reference around the note

# Reporting threshold for "reliable bass" shares in summaries and the chord timeline (the bass enters the
# model continuously through q; this threshold is only for describing it).
BASS_RELIABLE_Q = 0.5
# Integration correction (2026-12-01; docs/research/backend-finalization/implementation_summary.md): CENS of a
# digitally silent or near-silent `other` stem is not flat (normalization of near-zero frames), so silent
# stretches looked informative and received spurious chords. A segment whose mean 60-4000 Hz accompaniment
# band amplitude is below this fraction of the song's median frame amplitude (-40 dB, the same ratio as
# accompaniment.LEVEL_ABSENT) has no harmonic reference and abstains.
SILENT_SEGMENT_LEVEL = 0.01
# Number of interpretations listed per segment in the diagnostic chord timeline.
TIMELINE_TOP_N = 5

# ---------------------------------------------------------------- context constants (experiment 6/7 rules D)
CTX_CANDIDATE_BELOW = 0.5          # only notes with instantaneous H below this can be lifted
CTX_SUPPORTED = 2.0 / 3.0          # a neighbour "supports" when its own H >= this
CTX_LIFT_TO = 2.0 / 3.0            # lifted notes score at least this
CTX_NEIGHBOR_GAP_S = 0.30          # max gap for two notes to be melodic neighbours
CTX_SHORT_EMBELLISH_S = 0.35       # PASSING / NEIGHBOR duration limit (seconds, tempo-blind; see docs)
CTX_RESOLUTION_MAX_S = 1.0         # SUSPENSION duration limit
CTX_ANTICIPATION_MAX_S = 0.6       # ANTICIPATION duration limit
CTX_AFTER_WINDOW_S = 0.5           # harmony window after the note, used by ANTICIPATION
CTX_TOL = 1e-9                     # tolerance on every threshold comparison
CONTEXT_RULE_NAMES = {0: None, 1: "PASSING", 2: "NEIGHBOR", 3: "SUSPENSION", 5: "ANTICIPATION"}

# ---------------------------------------------------------------- diagnostics heuristics
# Heuristic flags only; neither has been validated against ground truth.
TEMPO_TYPICAL_BPM = (70.0, 170.0)  # outside -> possible tempo-octave error
TUNING_NEAR_QUARTER_TONE_CENTS = 40.0
CORE_DEVIATION_AMBIGUOUS_CENTS = 40.0



# ================================================================ note aggregation


def note_overlaps(edges: np.ndarray, start: np.ndarray, end: np.ndarray):
    """
    COO lists (note, segment, overlap seconds). A note with no positive overlap
    (zero length, or lying beyond the last chroma frame) gets its nearest segment
    at weight 1e-6.

    Port of experiment 3's note_weights with one fix: j0 is clamped to the last
    segment. The original indexed past the end for a note starting after the
    final edge (never reached on the 63 saved songs; parity is unaffected).
    """
    ni, si, ov = [], [], []
    nseg = len(edges) - 1
    for i, (a, b) in enumerate(zip(start, end)):
        j0 = min(max(int(np.searchsorted(edges, a, side="right")) - 1, 0), nseg - 1)
        j1 = min(int(np.searchsorted(edges, b, side="left")) - 1, nseg - 1)
        for j in range(j0, max(j1, j0) + 1):
            o = min(b, edges[j + 1]) - max(a, edges[j])
            if o > 0:
                ni.append(i)
                si.append(j)
                ov.append(o)
        if not ni or ni[-1] != i:
            ni.append(i)
            si.append(min(max(j0, 0), nseg - 1))
            ov.append(1e-6)
    return np.array(ni, dtype=int), np.array(si, dtype=int), np.array(ov, dtype=float)


def aggregate(seg_values: np.ndarray, coo, n_notes: int) -> np.ndarray:
    """Overlap-weighted mean over non-abstaining segments; NaN where every overlapped segment abstains."""
    ni, si, ov = coo
    if seg_values.ndim == 1:
        return aggregate(seg_values[:, None], coo, n_notes)[:, 0]
    valid = ~np.isnan(seg_values[si, 0])
    num = np.zeros((n_notes, seg_values.shape[1]))
    den = np.zeros(n_notes)
    np.add.at(num, ni[valid], ov[valid, None] * seg_values[si[valid]])
    np.add.at(den, ni[valid], ov[valid])
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den[:, None]
    out[den == 0] = np.nan
    return out


def dominant_segment(coo, n_notes: int) -> np.ndarray:
    ni, si, ov = coo
    best = np.full(n_notes, -1)
    bo = np.zeros(n_notes)
    for a, b, o in zip(ni, si, ov):
        if o > bo[a]:
            bo[a], best[a] = o, b
    return best


# ================================================================ melodic context (rules D)


@dataclass(frozen=True)
class ContextConfig:
    enabled: bool = True
    passing: bool = True
    neighbor: bool = True
    suspension: bool = True        # prepared by the same sung pitch, resolves down by step
    anticipation: bool = True      # the next note repeats this pitch over supporting harmony
    short_embellish_s: float = CTX_SHORT_EMBELLISH_S

    def as_dict(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "passing": self.passing, "neighbor": self.neighbor,
                "suspension": self.suspension, "anticipation": self.anticipation,
                "short_embellish_s": self.short_embellish_s, "neighbor_gap_s": CTX_NEIGHBOR_GAP_S,
                "resolution_max_s": CTX_RESOLUTION_MAX_S, "anticipation_max_s": CTX_ANTICIPATION_MAX_S,
                "candidate_below": CTX_CANDIDATE_BELOW, "supported_at": CTX_SUPPORTED, "lift_to": CTX_LIFT_TO,
                "after_window_s": CTX_AFTER_WINDOW_S}


def melodic_neighbours(start: np.ndarray, end: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """prev/next note index (-1 if none) for time-ordered notes separated by <= 0.30 s."""
    n = len(start)
    prev = np.array([i - 1 if i > 0 and start[i] - end[i - 1] <= CTX_NEIGHBOR_GAP_S + CTX_TOL else -1 for i in range(n)], dtype=int)
    nxt = np.array([i + 1 if i + 1 < n and start[i + 1] - end[i] <= CTX_NEIGHBOR_GAP_S + CTX_TOL else -1 for i in range(n)], dtype=int)
    return prev, nxt


def candidate_midi(midi: np.ndarray) -> np.ndarray:
    """(n, 12): for each pitch class, the MIDI note of that class nearest the sung note (tritone -> below)."""
    pc = midi % 12
    return midi[:, None] + ((np.arange(12)[None, :] - pc[:, None] + 6) % 12 - 6)


def context_codes(midi: np.ndarray, dur: np.ndarray, prev: np.ndarray, nxt: np.ndarray,
                  H_inst: np.ndarray, H_after: np.ndarray, cfg: ContextConfig) -> np.ndarray:
    """
    (n, 12) rule codes for every note and every candidate pitch class: 0 none,
    1 PASSING, 2 NEIGHBOR, 3 SUSPENSION, 5 ANTICIPATION. First enabled match wins.
    Evaluated for all 12 classes so diagnostics can compare the sung class with
    alternatives; the user-facing output reads the sung class only.
    """
    n = len(midi)
    out = np.zeros((n, 12), dtype=np.int8)
    if not cfg.enabled or n == 0:
        return out
    m = candidate_midi(midi)
    hp, hn = prev >= 0, nxt >= 0
    ip, inx = np.where(hp, prev, 0), np.where(hn, nxt, 0)
    sungH = H_inst[np.arange(n), midi % 12]
    sungH = np.where(np.isnan(sungH), -1.0, sungH)
    pok = hp & (sungH[ip] >= CTX_SUPPORTED)
    nok = hn & (sungH[inx] >= CTX_SUPPORTED)
    pm, nm = midi[ip], midi[inx]
    dp = m - pm[:, None]
    dn = nm[:, None] - m

    def step(d):
        return (np.abs(d) >= 1) & (np.abs(d) <= 2)

    short = (dur <= cfg.short_embellish_s + CTX_TOL)[:, None]
    res_ok = (dur <= CTX_RESOLUTION_MAX_S + CTX_TOL)[:, None]
    ant_ok = (dur <= CTX_ANTICIPATION_MAX_S + CTX_TOL)[:, None]
    P_, N_ = pok[:, None], nok[:, None]
    cand = np.nan_to_num(H_inst, nan=1.0) < CTX_CANDIDATE_BELOW
    rules = []
    if cfg.passing:
        rules.append((1, short & P_ & N_ & step(dp) & step(dn) & (np.sign(dp) == np.sign(dn))))
    if cfg.neighbor:
        rules.append((2, short & P_ & N_ & step(dp) & step(dn) & (nm == pm)[:, None]))
    if cfg.suspension:
        rules.append((3, res_ok & hp[:, None] & (m == pm[:, None]) & P_ & N_ & step(dn) & (dn < 0)))
    if cfg.anticipation:
        rules.append((5, ant_ok & hn[:, None] & (m == nm[:, None]) & N_ & (np.nan_to_num(H_after, nan=0.0) >= CTX_SUPPORTED)))
    done = ~cand
    for code, mk in rules:
        sel = mk & ~done
        out[sel] = code
        done |= mk
    return out


# ================================================================ diagnostics


def beat_diagnostics(frame_times: np.ndarray, beat_times: np.ndarray, tempo_bpm: float, edges: np.ndarray,
                     note_start: np.ndarray, note_end: np.ndarray) -> Dict[str, Any]:
    t0 = float(frame_times[0]) if frame_times.size else 0.0
    t1 = float(frame_times[-1]) if frame_times.size else 0.0
    dur = max(t1 - t0, 0.0)
    b = np.asarray(beat_times, dtype=float)
    b = b[(b > t0) & (b < t1 + 1e-6)] if frame_times.size else b
    out: Dict[str, Any] = {"n_tracked_beats": int(b.size), "analysis_duration_s": dur, "tempo_bpm_reported": float(tempo_bpm)}
    if b.size < 2:
        out.update({"grid": "fixed_0.5s_no_beats", "tracked_span_s": None, "tracked_span_share": 0.0,
                    "extrapolated_time_share": 1.0, "extrapolated_note_time_share": 1.0 if note_start.size else None,
                    "median_ibi_s": None, "mean_ibi_s": None, "ibi_cv": None, "tempo_bpm_from_mean_ibi": None, "internal_gaps": 0,
                    "tempo_outside_typical_range": None})
        return out
    lo, hi = float(b[0]), float(b[-1])
    ibi = np.diff(b)
    med = float(np.median(ibi))
    seg_lo, seg_hi = edges[:-1], edges[1:]
    inside = np.clip(np.minimum(seg_hi, hi) - np.maximum(seg_lo, lo), 0.0, None)
    total = float(np.sum(seg_hi - seg_lo))
    nd = note_end - note_start
    n_in = np.clip(np.minimum(note_end, hi) - np.maximum(note_start, lo), 0.0, None)
    # The tracker's tempo and median IBI are quantized to whole 23 ms frames (120 BPM
    # reports as 117.45); the mean IBI over the tracked span is sub-frame accurate.
    mean_ibi = (hi - lo) / (b.size - 1)
    bpm_ibi = 60.0 / mean_ibi if mean_ibi > 0 else None
    out.update({
        "grid": "tracked_beats_with_median_ibi_extrapolation",
        "tracked_span_s": [lo, hi],
        "tracked_span_share": float((hi - lo) / dur) if dur > 0 else None,
        "untracked_lead_s": float(lo - t0), "untracked_tail_s": float(t1 - hi),
        "extrapolated_time_share": float(1.0 - inside.sum() / total) if total > 0 else None,
        "extrapolated_note_time_share": float(1.0 - n_in.sum() / nd.sum()) if nd.size and nd.sum() > 0 else None,
        "median_ibi_s": med,
        "mean_ibi_s": float(mean_ibi),
        "ibi_cv": float(np.std(ibi) / med) if med > 0 else None,
        "internal_gaps": int(np.sum(ibi > 1.8 * med)),
        "tempo_bpm_from_mean_ibi": bpm_ibi,
        # Heuristic: tracked tempo outside 70-170 BPM is where half/double-time errors
        # usually live (librosa's 120 BPM prior reports 180 BPM clicks as 89 BPM). A
        # flag for review, not a correction.
        "tempo_outside_typical_range": bool(bpm_ibi is not None and not (TEMPO_TYPICAL_BPM[0] <= bpm_ibi <= TEMPO_TYPICAL_BPM[1])),
    })
    return out


def tuning_diagnostics(tuning_cents: float, core_cents: Optional[np.ndarray], durations: np.ndarray) -> Dict[str, Any]:
    """
    Pitch-class assignment is ambiguous when the reference grid sits near a
    quarter tone (+-50 c) from A440 (the estimate can wrap, relabelling chroma, bass
    and vocal together by a semitone) or when the sung notes sit near +-50 c from
    the tuning-corrected grid.
    """
    out: Dict[str, Any] = {"tuning_offset_cents": float(tuning_cents),
                           "near_quarter_tone": bool(abs(tuning_cents) >= TUNING_NEAR_QUARTER_TONE_CENTS)}
    if core_cents is None or core_cents.size == 0:
        out.update({"note_core_cents_median": None, "note_time_share_near_half_semitone": None})
        return out
    ok = np.isfinite(core_cents)
    if not ok.any():
        out.update({"note_core_cents_median": None, "note_time_share_near_half_semitone": None})
        return out
    w = durations[ok]
    amb = np.abs(core_cents[ok]) > CORE_DEVIATION_AMBIGUOUS_CENTS
    out["note_core_cents_median"] = float(np.median(core_cents[ok]))
    out["note_time_share_near_half_semitone"] = float(np.sum(w[amb]) / np.sum(w)) if np.sum(w) > 0 else None
    return out


# ================================================================ public entry point


def _f(x: Any) -> Optional[float]:
    """JSON-safe float: NaN/inf -> None."""
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def _tier_reason(h: float) -> str:
    """Nearest tier of an expected-tier value (bins centred on 1, 2/3, 1/3, 0)."""
    if h >= 5.0 / 6.0:
        return "T1_CHORD_TONE"
    if h >= 0.5:
        return "T2_STABLE_EXTENSION"
    if h >= 1.0 / 6.0:
        return "T3_TENSION"
    return "T4_CLASH"


def _wmean(v: np.ndarray, w: np.ndarray) -> Optional[float]:
    ok = np.isfinite(v) & np.isfinite(w)
    if not ok.any() or w[ok].sum() <= 0:
        return None
    return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok]))


def _interp(i: int) -> Dict[str, Any]:
    q, r = INTERPRETATIONS[i]
    return {"chord": INTERP_NAMES[i], "root": PC_NAMES[r], "quality": q}


def _segment_chord(ci: "CH.ChordInference", j: int) -> Optional[Dict[str, Any]]:
    """Top interpretation of segment j with its relative weight and the weight of its root (reporting only)."""
    if j < 0 or ci.abstained[j]:
        return None
    i = int(np.argsort(-ci.weights[j], kind="stable")[0])
    q = float(ci.bass_q[j])
    return {**_interp(i), "weight": _f(ci.weights[j, i]), "root_weight": _f(ci.root_weights[j, ROOT[i]]),
            "bass_pitch_class": PC_NAMES[int(np.argmax(ci.bass_b[j]))] if q > 0 else None, "bass_reliability": q}


def _bass_role(ci: "CH.ChordInference", j: int) -> Optional[str]:
    """Relation of a reliable segment bass to the segment's top interpretation: root / chord_tone / non_chord."""
    if ci.abstained[j] or ci.bass_q[j] < BASS_RELIABLE_Q:
        return None
    i = int(np.argsort(-ci.weights[j], kind="stable")[0])
    q, r = INTERPRETATIONS[i]
    iv = (int(np.argmax(ci.bass_b[j])) - r) % 12
    return "root" if iv == 0 else "chord_tone" if iv in QUALITIES[q] else "non_chord"


def chord_timeline(ci: "CH.ChordInference", edges: np.ndarray, beat_times: np.ndarray, detail: bool = False,
                   evidence: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> List[Dict[str, Any]]:
    """
    Per beat segment: span, tracked or extrapolated grid, whether it is scored, the top interpretation and its
    root weight, and the bass reading. `detail` adds the top interpretations with their acoustic cosine and
    bass log-likelihood, the chroma informativeness and the excess-fit evidence diagnostic. Weights are
    relative harmonic plausibilities, not probabilities.
    """
    out: List[Dict[str, Any]] = []
    b_in = beat_times[(beat_times > edges[0]) & (beat_times < edges[-1])] if beat_times.size else beat_times
    for j in range(len(edges) - 1):
        tracked = bool(b_in.size >= 2 and edges[j] >= b_in[0] - 1e-9 and edges[j + 1] <= b_in[-1] + 1e-9)
        q = float(ci.bass_q[j])
        top = _segment_chord(ci, j)
        rec: Dict[str, Any] = {
            "start_s": _f(edges[j]), "end_s": _f(edges[j + 1]), "beat_grid": "tracked" if tracked else "extrapolated",
            "scored": bool(not ci.abstained[j]),
            "top": None if top is None else {k: top[k] for k in ("chord", "root", "quality", "weight", "root_weight")},
            "bass": {"pitch_class": PC_NAMES[int(np.argmax(ci.bass_b[j]))] if q > 0 else None, "reliability": q},
        }
        if detail:
            rec["informativeness"] = _f(ci.informativeness[j])
            if not ci.abstained[j]:
                rec["top_interpretations"] = [
                    {**_interp(int(i)), "weight": _f(ci.weights[j, i]), "cosine": _f(ci.cosine[j, i]),
                     "bass_loglik": _f(ci.bass_ll[j, i])}
                    for i in np.argsort(-ci.weights[j], kind="stable")[:TIMELINE_TOP_N]]
                rw = ci.root_weights[j]
                rec["top_roots"] = [{"root": PC_NAMES[int(r)], "weight": _f(rw[r])} for r in np.argsort(-rw, kind="stable")[:3]]
            if evidence is not None:
                c = evidence[0][j]
                kbest = int(np.argmax(c))
                rec["excess_fit_best"] = {"set": SETS.names[kbest], "excess_fit": _f(c[kbest]), "pearson_fit": _f(evidence[1][j, kbest]),
                                          "passes_gamma": bool(c[kbest] >= GAMMA)}
        out.append(rec)
    return out


INTERPRETATION = (
    "Ordinal index in [0, 1]: duration-weighted expected tier of each sung pitch class under the "
    "chords estimated from the accompaniment and bass (1 chord tone, 2/3 stable extension, 1/3 tension, "
    "0 clash). Theory-derived and not listener-validated; not a percentage; a low value is not by "
    "itself evidence of a mistake; never combine with intonation."
)


def silent_segments(band_energy: Optional[np.ndarray], frame_times: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """(n_segments,) True where the accompaniment band amplitude is below SILENT_SEGMENT_LEVEL of the song median."""
    n = len(edges) - 1
    if band_energy is None or np.size(band_energy) == 0:
        return np.zeros(n, dtype=bool)
    e = np.asarray(band_energy, dtype=float)
    k = min(e.size, frame_times.size)
    e, t = e[:k], frame_times[:k]
    ref = float(np.median(e[e > 0])) if np.any(e > 0) else 0.0
    if ref <= 0:
        return np.ones(n, dtype=bool)
    idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n - 1)
    sums = np.bincount(idx, weights=e, minlength=n)
    cnt = np.bincount(idx, minlength=n)
    mean = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)
    with np.errstate(invalid="ignore"):
        level = np.sqrt(mean / ref)
    return np.where(np.isfinite(level), level < SILENT_SEGMENT_LEVEL, False)


def _config() -> Dict[str, Any]:
    return {
        "method": METHOD_ID, "version": METHOD_VERSION,
        "chord_inference": "cosine(beat CENS of `other`, 132 interpretations)/tau + beta * bass log-likelihood; "
                           "forward-backward marginals with learned rotation-invariant transitions",
        "cosine_tau": CH.COSINE_TAU, "bass_beta": CH.BASS_BETA, "bass_root_p": CH.BASS_ROOT_P,
        "bass_nonchord_p": CH.BASS_NONCHORD_P, "p_stay": CH.P_STAY, "kappa": KAPPA,
        "silent_segment_level": SILENT_SEGMENT_LEVEL,
        "interpretations": NI, "qualities": list(QUALITIES), "tier_table": "B (experiment 6)", "tier_values": TIER_VALUES.tolist(),
        "transitions": CH.transitions_info(),
        "bass_extractor": {"method": "librosa.pyin", "sample_rate": BASS_SR, "fmin_hz": BASS_FMIN_HZ, "fmax_hz": BASS_FMAX_HZ,
                           "frame_length": BASS_FRAME, "hop_length": BASS_HOP, "voiced_prob_min": BASS_VOICED_PROB_MIN,
                           "aggregation": "longest contiguous same-pitch-class run per beat segment; q = run share"},
        "identity_spread_min_weight": CH.IDENTITY_MIN_WEIGHT, "identity_diffuse_top_n": CH.IDENTITY_DIFFUSE_TOP_N,
        "research_configuration": "F_pyin @ intermediate (MSE) operating point, "
                                  "ml/experiments/axis1_bass_aware_inference/results/frozen_audio.json",
        "excluded_by_design": ["key prior", "chord-quality frequency prior", "repetition prior (M3r)",
                               "bass-informed transitions", "sharp operating point", "Viterbi decoding",
                               "Pearson / excess-fit chord weighting (retired chord_v1)", "D_key",
                               "STEP_RESOLUTION", "CROSSES_CHANGE", "ESCAPE", "APPOGGIATURA"],
    }


def score_harmonic_fit(
    segments: Sequence[Dict[str, Any]],
    salience: np.ndarray,
    frame_times: np.ndarray,
    beat_times: np.ndarray,
    bass_track: BassTrack,
    *,
    tempo_bpm: float = 0.0,
    tuning_cents: float = 0.0,
    has_accompaniment: bool = True,
    context: ContextConfig = ContextConfig(),
    include_debug: bool = False,
    reference_reason: Optional[str] = None,
    chroma_version: Optional[str] = None,
    note_reference_mask: Optional[Sequence[bool]] = None,
    accompaniment_band_energy: Optional[np.ndarray] = None,
    return_arrays: bool = False,
) -> Dict[str, Any]:
    """
    Score note segments (dicts with start, end, pitch_class, target_note, duration_s; core_median_cents
    optional) against the accompaniment. `bass_track` is the pYIN track of the bass stem on the same tuning.

    Does NOT mutate `segments`. Returns a JSON-safe dict with `summary`, `notes`, `chord_timeline`,
    `diagnostics`, `config` (every float finite or None); with `return_arrays`, also `arrays` (numpy, for
    parity checks only -- strip before serializing).
    """
    n = len(segments)
    order = np.argsort(np.array([float(s["start"]) for s in segments]), kind="stable") if n else np.zeros(0, int)
    segs = [segments[i] for i in order]
    st = np.array([float(s["start"]) for s in segs], dtype=float)
    en = np.array([float(s["end"]) for s in segs], dtype=float)
    pc = np.array([int(s["pitch_class"]) % 12 for s in segs], dtype=int)
    midi = np.array([int(s.get("target_note", s["pitch_class"])) for s in segs], dtype=int)
    if n and not np.array_equal(midi % 12, pc):
        raise ValueError("segment pitch_class disagrees with target_note % 12")
    dur = np.clip(en - st, 0.0, None)
    core = np.array([np.nan if s.get("core_median_cents") is None else float(s["core_median_cents"]) for s in segs], dtype=float) if n else np.zeros(0)

    salience = np.asarray(salience, dtype=float)
    frame_times = np.asarray(frame_times, dtype=float)
    beat_times = np.asarray(beat_times, dtype=float)
    finite_chroma = salience.ndim == 2 and salience.shape[0] == 12 and salience.shape[1] > 0 and np.all(np.isfinite(salience))
    cfg_out = dict(_config(), context=context.as_dict(), chroma_version=chroma_version)
    tdiag = tuning_diagnostics(tuning_cents, core, dur)

    if not has_accompaniment or not finite_chroma or n == 0:
        reason = ((reference_reason or "no accompaniment (a cappella guard)") if not has_accompaniment
                  else "no usable chroma" if not finite_chroma else "no notes")
        notes_out = [{"index": int(order[i]), "start_s": _f(st[i]), "end_s": _f(en[i]), "duration_s": _f(dur[i]),
                      "pitch_class": int(pc[i]), "pitch_name": PC_NAMES[pc[i]], "scored": False,
                      "reference_status": STATUS_NO_REFERENCE, "harmonic_compatibility": None,
                      "reason_code": "UNSCORED_NO_HARMONIC_REFERENCE", "rule_band": None, "chord_identity_spread": None,
                      "context": None, "beat_extrapolated_share": None, "dominant_chord": None} for i in range(n)]
        return {"summary": {"status": STATUS_NO_REFERENCE, "unscored_reason": reason, "harmonic_compatibility_index": None,
                            "context_adjusted_index": None, "context_enabled": context.enabled,
                            "notes_total": n, "notes_scored": 0, "scored_note_time_share": 0.0 if n else None,
                            "harmonic_reference_coverage": None, "bass": None, "interpretation": INTERPRETATION},
                "notes": notes_out, "chord_timeline": [], "diagnostics": {"tuning": tdiag, "beats": None}, "config": cfg_out}

    edges = beat_segments(frame_times, beat_times)
    v = segment_mean_chroma(salience, frame_times, edges)
    b, q = aggregate_longest(bass_track, edges)
    silent = silent_segments(accompaniment_band_energy, frame_times, edges)
    ci = CH.infer(v, b, q, silent=silent)

    coo = note_overlaps(edges, st, en)
    H = aggregate(ci.H, coo, n)                       # (n, 12)
    LO = aggregate(ci.band_lo, coo, n)
    HI = aggregate(ci.band_hi, coo, n)
    SP = aggregate(ci.spread, coo, n)
    dom = dominant_segment(coo, n)
    H_after = aggregate(ci.H, note_overlaps(edges, en, en + CTX_AFTER_WINDOW_S), n)
    # Notes with no local harmonic reference (unaccompanied passage; computed upstream from the stems, not
    # from chord evidence) are unscored, and cannot support a neighbour's context.
    no_ref = np.zeros(n, dtype=bool)
    if note_reference_mask is not None:
        no_ref = ~np.asarray(note_reference_mask, dtype=bool)[order] if n else no_ref
        for arr in (H, LO, HI, SP):
            arr[no_ref] = np.nan

    prev, nxt = melodic_neighbours(st, en)
    codes = context_codes(midi, dur, prev, nxt, H, H_after, context)

    ni, si, ov = coo
    tot = np.zeros(n)
    np.add.at(tot, ni, ov)
    b_in = beat_times[(beat_times > edges[0]) & (beat_times < edges[-1])]
    tracked = (edges[:-1] >= b_in[0] - 1e-9) & (edges[1:] <= b_in[-1] + 1e-9) if b_in.size >= 2 else np.zeros(len(edges) - 1, bool)
    extra = np.zeros(n)
    mk = ~tracked[si]
    np.add.at(extra, ni[mk], ov[mk])

    idx = np.arange(n)
    sungH = H[idx, pc]
    scored = np.isfinite(sungH)
    ctxH = np.where(codes[idx, pc] > 0, np.maximum(sungH, CTX_LIFT_TO), sungH)
    evidence = None
    if include_debug:
        r_fit, _, c_fit = excess_fit(v)
        evidence = (c_fit, r_fit)

    notes_out: List[Dict[str, Any]] = []
    dom_root_w = np.full(n, np.nan)
    for i in range(n):
        status_i = STATUS_NO_REFERENCE if no_ref[i] else STATUS_SCORED if scored[i] else STATUS_INSUFF
        dc = _segment_chord(ci, int(dom[i])) if scored[i] else None
        if dc is not None:
            dom_root_w[i] = dc["root_weight"]
        rec: Dict[str, Any] = {
            "index": int(order[i]), "start_s": _f(st[i]), "end_s": _f(en[i]), "duration_s": _f(dur[i]),
            "pitch_class": int(pc[i]), "pitch_name": PC_NAMES[pc[i]], "scored": bool(scored[i]),
            "reference_status": status_i,
            "harmonic_compatibility": _f(sungH[i]),
            "reason_code": (_tier_reason(float(sungH[i])) if scored[i] else
                            "ABSTAIN_NO_LOCAL_HARMONIC_REFERENCE" if no_ref[i] else "ABSTAIN_UNINFORMATIVE_CHROMA"),
            "rule_band": [_f(LO[i, pc[i]]), _f(HI[i, pc[i]])] if scored[i] else None,
            "chord_identity_spread": _f(SP[i, pc[i]]) if scored[i] else None,
            "context": ({"rule": CONTEXT_RULE_NAMES[int(codes[i, pc[i]])], "adjusted": _f(ctxH[i])}
                        if context.enabled and scored[i] else None),
            "beat_extrapolated_share": float(extra[i] / tot[i]) if tot[i] > 0 else None,
            "dominant_chord": dc,
        }
        if include_debug:
            j = int(dom[i])
            top: List[Dict[str, Any]] = []
            if j >= 0 and not ci.abstained[j]:
                for k in np.argsort(-ci.weights[j], kind="stable")[:3]:
                    top.append({**_interp(int(k)), "weight": _f(ci.weights[j, k]), "cosine": _f(ci.cosine[j, k]),
                                "bass_loglik": _f(ci.bass_ll[j, k])})
            rec["debug"] = {
                "dominant_segment": j, "segment_s": [_f(edges[j]), _f(edges[j + 1])] if j >= 0 else None,
                "segment_scored": bool(j >= 0 and not ci.abstained[j]),
                "weight_kind": "relative harmonic plausibility (forward-backward marginal), NOT a calibrated probability",
                "top_interpretations": top,
                "identity_diffuse": bool(ci.diffuse[j]) if j >= 0 else None,
                "H_all_pitch_classes": [_f(x) for x in H[i]],
            }
        notes_out.append(rec)

    w = dur
    sw = w[scored]
    sH = sungH[scored]
    total_w = float(w.sum())
    seg_len = np.diff(edges)
    dist = None
    if scored.any() and sw.sum() > 0:
        bins = {"T1_CHORD_TONE": sH >= 5 / 6, "T2_STABLE_EXTENSION": (sH >= 0.5) & (sH < 5 / 6),
                "T3_TENSION": (sH >= 1 / 6) & (sH < 0.5), "T4_CLASH": sH < 1 / 6}
        dist = {
            "note_time_share_by_nearest_tier": {k: float(sw[mk_].sum() / sw.sum()) for k, mk_ in bins.items()},
            "percentiles_unweighted": {f"p{p}": float(np.percentile(sH, p)) for p in (10, 25, 50, 75, 90)},
        }
    lo_s, hi_s, sp_s = LO[idx, pc][scored], HI[idx, pc][scored], SP[idx, pc][scored]
    rel = (~ci.abstained) & (ci.bass_q >= BASS_RELIABLE_Q)
    roles = [_bass_role(ci, j) for j in range(len(seg_len))]
    rel_len = float(seg_len[rel].sum())
    bass_summary = {
        "voiced_frame_share": bass_track.voiced_share,
        "scored_segment_time_share_reliable": (rel_len / float(seg_len[~ci.abstained].sum())) if (~ci.abstained).any() else None,
        "median_reliability_scored_segments": float(np.median(ci.bass_q[~ci.abstained])) if (~ci.abstained).any() else None,
        "reliable_bass_relation_to_top_chord": ({k: float(seg_len[[r == k for r in roles]].sum() / rel_len)
                                                 for k in ("root", "chord_tone", "non_chord")} if rel_len > 0 else None),
        "reliability_threshold_for_these_shares": BASS_RELIABLE_Q,
        "extraction_seconds": bass_track.seconds,
    }
    summary = {
        "status": STATUS_SCORED if scored.any() else STATUS_INSUFF,
        "harmonic_compatibility_index": _wmean(sH, sw),
        "rule_band_index": [_wmean(lo_s, sw), _wmean(hi_s, sw)],
        "mean_chord_identity_spread": _wmean(sp_s, sw),
        "note_time_share_identity_spread_ge_1_3": (float(sw[sp_s >= 1 / 3 - 1e-9].sum() / sw.sum()) if sw.sum() > 0 else None),
        "context_enabled": context.enabled,
        "context_rules": [r for r, on in (("PASSING", context.passing), ("NEIGHBOR", context.neighbor),
                                          ("SUSPENSION", context.suspension), ("ANTICIPATION", context.anticipation)) if on and context.enabled],
        "context_adjusted_index": _wmean(ctxH[scored], sw) if context.enabled else None,
        "notes_context_lifted": int(np.sum((codes[idx, pc] > 0) & scored)) if context.enabled else None,
        "notes_total": n,
        "notes_scored": int(scored.sum()),
        "notes_without_local_reference": int(no_ref.sum()),
        "notes_uninformative_chroma": int(np.sum(~scored & ~no_ref)),
        "scored_note_time_share": float(sw.sum() / total_w) if total_w > 0 else None,
        "harmonic_reference_coverage": {
            "song_time_share_scored_segments": float(seg_len[~ci.abstained].sum() / seg_len.sum()) if seg_len.sum() > 0 else None,
            "note_time_share_scored": float(sw.sum() / total_w) if total_w > 0 else None,
        },
        "mean_dominant_root_weight": _wmean(dom_root_w[scored], sw),
        "bass": bass_summary,
        "score_distribution": dist,
        "interpretation": INTERPRETATION,
    }
    diagnostics = {
        "beats": beat_diagnostics(frame_times, beat_times, tempo_bpm, edges, st, en),
        "tuning": tdiag,
        "segments": {"n": int(len(edges) - 1), "abstained": int(ci.abstained.sum()),
                     "abstained_silent_accompaniment": int(silent.sum()),
                     "identity_diffuse_segments": int(ci.diffuse.sum())},
    }
    if include_debug:
        diagnostics["chord_distributions"] = {
            "interpretations": INTERP_NAMES,
            "weight_kind": "relative harmonic plausibility, NOT a calibrated probability",
            "segment_edges_s": [_f(e) for e in edges],
            "weights": [None if ci.abstained[j] else [round(float(x), 6) for x in ci.weights[j]] for j in range(len(edges) - 1)],
        }
    out = {"summary": summary, "notes": notes_out,
           "chord_timeline": chord_timeline(ci, edges, beat_times, detail=include_debug, evidence=evidence),
           "diagnostics": diagnostics, "config": cfg_out}
    if return_arrays:
        out["arrays"] = {"edges": edges, "V": v, "weights": ci.weights, "H": ci.H, "bass_b": b, "bass_q": q,
                         "abstained": ci.abstained, "note_H": sungH}
    return out
