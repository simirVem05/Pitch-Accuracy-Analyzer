"""
Axis 1 -- harmonic fit. The only Axis 1 algorithm in the backend; method id "chord_v1".

Are the notes the singer chose harmonically compatible with the accompaniment at the time
they are sung? A self-contained numpy port of the configuration selected offline in
ml/experiments/axis1_* (records: ml/experiments/axis1_backend_integration/):

  chord evidence  experiment 4 "M1" (= experiment 3 Dchord_Bfb), no context prior
  tier table      experiment 6 Table B (= experiment 2's table + six corrections)
  uncertainty     experiment 6 model C (rule band + chord-identity spread, reported
                  separately, never folded into one confidence number)
  context         experiment 6/7 final rules D: PASSING, exact-return NEIGHBOR
                  (+ optional prepared SUSPENSION, same-pitch ANTICIPATION), 0.35 s

Nothing here imports from ml/ or reads data/: production must not depend on experiment
scripts or Git-ignored files. Bit-for-bit parity with the experiment code was checked by
ml/experiments/axis1_backend_integration/parity_check.py (at the commit recorded there), and
parity of this file with that version by ml/experiments/backend_consolidation/axis1_parity.py.

What the output is, and is not
------------------------------
The note score is the *expected ordinal tier* of the sung pitch class under the estimated
chord distribution of the accompaniment (T1 chord tone 1, T2 stable extension 2/3, T3
tension 1/3, T4 clash 0). It is a theory-derived ordinal index, NOT a validated percentage
and NOT a perceptual judgement: no listener data has been collected. It is not key
compliance, not a test of whether the note is literally present in the accompaniment, and
not a comparison with the original melody. Chord identity is estimated from the
accompaniment chroma only; the vocal pitch is never used to decide which chord is present,
so the score cannot search for a chord that makes the sung note fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


METHOD_ID = "chord_v1"
METHOD_VERSION = "1.0.0-provisional"

PC_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# ---------------------------------------------------------------- vocabulary
#
# Order matters: the merged-set vocabulary is built by iterating quality in this
# order, then root 0..11, keeping the first occurrence of each pitch set. That
# reproduces experiment 2's 112 sets and their member order exactly.
QUALITIES: Dict[str, Tuple[int, ...]] = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "power": (0, 7),
    "dom7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10), "hdim7": (0, 3, 6, 10),
}
QUALITY_SUFFIX = {"maj": "", "min": "m", "dim": "dim", "aug": "+", "sus2": "sus2", "sus4": "sus4", "power": "5",
                  "dom7": "7", "maj7": "maj7", "min7": "m7", "hdim7": "m7b5"}

# Tier value per tier index: T1 chord tone, T2 stable extension, T3 tension usable
# with context, T4 clash without stylistic licence. Linear ordinal spacing; the
# spacing is a modelling choice that has not been calibrated against listeners.
TIER_VALUES = np.array([1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0])
TIER_NAMES = ("T1", "T2", "T3", "T4")

# Table B: tier index for each interval 0..11 above the root (experiment 6,
# compat_rules.B_IDX). It equals experiment 2's table A except six cells moved to
# the nearest bound of their chord-scale-theory range:
#   b5/#11 over maj, sus2, sus4, power  T4 -> T3   (experiment 7 supports maj on
#                                                   POP909; the others are untested)
#   11 and b13 over dim                  T3 -> T2   (thin evidence)
# Experiment 7's four mechanically-passing tier changes were rejected and are NOT here.
TABLE_B: Dict[str, Tuple[int, ...]] = {
    "maj":   (0, 3, 1, 2, 0, 2, 2, 0, 3, 1, 2, 1),
    "min":   (0, 3, 1, 0, 3, 1, 2, 0, 2, 2, 1, 2),
    "dim":   (0, 3, 2, 0, 3, 1, 0, 3, 1, 1, 1, 3),
    "aug":   (0, 3, 1, 3, 0, 3, 1, 3, 0, 3, 1, 2),
    "sus2":  (0, 3, 0, 2, 1, 1, 2, 0, 3, 1, 1, 2),
    "sus4":  (0, 3, 1, 2, 2, 0, 2, 0, 3, 1, 1, 2),
    "power": (0, 3, 1, 1, 1, 1, 2, 0, 2, 2, 1, 2),
    "dom7":  (0, 2, 1, 2, 0, 2, 2, 0, 2, 1, 0, 3),
    "maj7":  (0, 3, 1, 2, 0, 2, 1, 0, 3, 1, 3, 0),
    "min7":  (0, 3, 1, 0, 3, 1, 2, 0, 2, 1, 0, 3),
    "hdim7": (0, 2, 1, 0, 3, 1, 0, 3, 1, 3, 0, 3),
}

# Model C rule band: (most generous, harshest) tier index per interval over every
# chord-scale reading of the quality (experiment 6, compat_rules.BAND). A wide
# band marks a cell whose tier depends on harmonic function, mode or style, which
# a static table cannot know.
RULE_BAND: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {
    "maj":   ((0, 2, 1, 2, 0, 2, 1, 0, 2, 1, 1, 1), (0, 3, 3, 2, 0, 3, 2, 0, 3, 3, 2, 3)),
    "min":   ((0, 2, 1, 0, 3, 1, 2, 0, 2, 1, 1, 1), (0, 3, 3, 0, 3, 1, 2, 0, 3, 3, 3, 3)),
    "dim":   ((0, 2, 1, 0, 3, 1, 0, 3, 1, 1, 1, 1), (0, 3, 3, 0, 3, 1, 0, 3, 1, 3, 3, 3)),
    "aug":   ((0, 2, 1, 1, 0, 2, 1, 3, 0, 2, 1, 1), (0, 3, 3, 3, 0, 3, 3, 3, 0, 3, 3, 3)),
    "sus2":  ((0, 3, 0, 2, 1, 1, 1, 0, 2, 1, 1, 1), (0, 3, 0, 2, 3, 3, 2, 0, 3, 3, 2, 3)),
    "sus4":  ((0, 2, 1, 1, 2, 0, 2, 0, 2, 1, 1, 1), (0, 3, 3, 2, 3, 0, 2, 0, 3, 3, 2, 3)),
    "power": ((0, 2, 1, 1, 1, 1, 1, 0, 2, 1, 1, 1), (0, 3, 3, 2, 3, 3, 2, 0, 3, 3, 2, 3)),
    "dom7":  ((0, 2, 1, 2, 0, 2, 1, 0, 2, 1, 0, 3), (0, 3, 3, 2, 0, 3, 2, 0, 3, 3, 0, 3)),
    "maj7":  ((0, 3, 1, 2, 0, 2, 1, 0, 3, 1, 3, 0), (0, 3, 1, 2, 0, 3, 2, 0, 3, 1, 3, 0)),
    "min7":  ((0, 2, 1, 0, 3, 1, 2, 0, 2, 1, 0, 3), (0, 3, 3, 0, 3, 1, 2, 0, 3, 3, 0, 3)),
    "hdim7": ((0, 2, 1, 0, 3, 1, 0, 3, 1, 3, 0, 3), (0, 3, 3, 0, 3, 1, 0, 3, 1, 3, 0, 3)),
}

for _q, _iv in QUALITIES.items():
    assert all(TABLE_B[_q][i] == 0 for i in _iv), f"chord tones of {_q} must be T1"
    assert sum(1 for t in TABLE_B[_q] if t == 0) == len(_iv), f"only chord tones of {_q} may be T1"
    _best, _worst = RULE_BAND[_q]
    assert all(b <= p <= w for b, p, w in zip(_best, TABLE_B[_q], _worst)), f"Table B outside its band for {_q}"

# ---------------------------------------------------------------- evidence constants
#
# Excess fit c = r - m, where r is the Pearson correlation of a segment's chroma
# with a binary chord template and m is the median, over 200 fixed pitch-class
# permutations of the same chroma, of the best fit any template achieves. Raw
# correlation and softmax posteriors are confident on noise; excess fit is not
# (experiment 3), and it is the only calibrated-looking confidence signal measured
# against real labels (experiment 5: AUROC 0.79; softmax posterior 0.61).
N_PERM = 200
PERM_SEED_BASE = 20261128          # permutation i uses default_rng(PERM_SEED_BASE + i)
GAMMA = 0.10                       # excess fit needed for a chord to be eligible
KAPPA = 0.013909029140657012       # chroma informativeness below which the segment abstains
TAU = 0.02                         # softmax temperature over Pearson fit in LOW_EVIDENCE segments
EVIDENCE_CHUNK = 400               # rows per evidence matmul (kept for bitwise parity)
NO_BEATS_GRID_S = 0.5              # segment length when fewer than 2 beats are tracked

# A hypothesis enters the chord-identity spread when its weight is at least this.
IDENTITY_MIN_WEIGHT = 0.1
# If none reaches it (a diffuse LOW_EVIDENCE distribution), the spread is taken over
# the top-N hypotheses instead and the segment is flagged `identity_diffuse`. This
# fallback is a backend decision, not an experimental result.
IDENTITY_DIFFUSE_TOP_N = 5

STATUS_CHORD, STATUS_LOW, STATUS_INSUFF = "CHORD", "LOW_EVIDENCE", "INSUFFICIENT"
STATUS_NO_REFERENCE = "NO_HARMONIC_REFERENCE"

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


# ================================================================ vocabulary


@dataclass(frozen=True)
class ChordVocabulary:
    names: List[str]
    members: List[List[Tuple[str, int]]]      # (quality, root) interpretations of each pitch set
    binary: np.ndarray                         # (K, 12) unit-norm binary templates
    tiers: np.ndarray                          # (K, 12) Table B values, mean over interpretations
    band_lo: np.ndarray                        # (K, 12) harshest band value (min over interpretations)
    band_hi: np.ndarray                        # (K, 12) most generous band value (max over interpretations)
    interp_points: List[np.ndarray]            # per set: (n_interp, 12) Table B values per interpretation

    @property
    def K(self) -> int:
        return len(self.names)


def _rotate(values_by_interval: np.ndarray, root: int) -> np.ndarray:
    v = np.zeros(12)
    v[(root + np.arange(12)) % 12] = values_by_interval
    return v


def build_vocabulary() -> ChordVocabulary:
    by_set: Dict[frozenset, List[Tuple[str, int]]] = {}
    order: List[frozenset] = []
    for q, ivs in QUALITIES.items():
        for r in range(12):
            s = frozenset((r + i) % 12 for i in ivs)
            if s not in by_set:
                by_set[s] = []
                order.append(s)
            by_set[s].append((q, r))
    names, members, B, T, LO, HI, pts_all = [], [], [], [], [], [], []
    for s in order:
        m = by_set[s]
        names.append("/".join(f"{PC_NAMES[r]}{QUALITY_SUFFIX[q]}" for q, r in m))
        members.append(m)
        b = np.zeros(12)
        b[list(s)] = 1.0
        B.append(b / np.linalg.norm(b))
        pts = np.array([_rotate(TIER_VALUES[np.array(TABLE_B[q])], r) for q, r in m])
        lo = np.array([_rotate(TIER_VALUES[np.array(RULE_BAND[q][1])], r) for q, r in m])
        hi = np.array([_rotate(TIER_VALUES[np.array(RULE_BAND[q][0])], r) for q, r in m])
        T.append(pts.mean(axis=0))
        LO.append(lo.min(axis=0))
        HI.append(hi.max(axis=0))
        pts_all.append(pts)
    return ChordVocabulary(names, members, np.array(B), np.array(T), np.array(LO), np.array(HI), pts_all)


VOCAB = build_vocabulary()
K = VOCAB.K
assert K == 112, K

PERMS = np.array([np.random.default_rng(PERM_SEED_BASE + i).permutation(12) for i in range(N_PERM)])
_Tc = VOCAB.binary - VOCAB.binary.mean(axis=1, keepdims=True)
_Tn = np.linalg.norm(_Tc, axis=1)
# r(pi(v), T) == r(v, pi^-1(T)): permute the templates once rather than every segment.
_inv = np.argsort(PERMS, axis=1)
_TcP = _Tc[:, _inv].transpose(1, 0, 2)               # (P, K, 12)
_FLAT = _TcP.reshape(-1, 12).T                       # (12, P*K)
_DENOM = np.tile(_Tn, N_PERM)


# ================================================================ beat segments


def beat_segments(frame_times: np.ndarray, beat_times: np.ndarray) -> np.ndarray:
    """
    Segment edges (seconds) covering the whole chromagram.

    Tracked beats are used where they exist; outside the tracked span the grid is
    extrapolated at the median inter-beat interval. With fewer than two beats a
    fixed 0.5 s grid is used. Extrapolated segments are reported in diagnostics,
    never presented as tracked.
    """
    t0, t1 = float(frame_times[0]), float(frame_times[-1]) + 1e-6
    b = np.asarray(beat_times, dtype=float)
    b = b[(b > t0) & (b < t1)]
    if b.size < 2:
        return np.arange(t0, t1 + NO_BEATS_GRID_S, NO_BEATS_GRID_S)
    med = float(np.median(np.diff(b)))
    pre = np.arange(b[0] - med, t0 - med, -med)[::-1]
    post = np.arange(b[-1] + med, t1 + med, med)
    edges = np.concatenate([pre, b, post])
    edges = np.concatenate([[t0], edges[(edges > t0) & (edges < t1)], [t1]])
    return np.unique(edges)


def segment_mean_chroma(chroma: np.ndarray, frame_times: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """chroma (12, n_frames) -> (n_segments, 12) mean over frames inside each segment."""
    idx = np.searchsorted(edges, frame_times, side="right") - 1
    idx = np.clip(idx, 0, len(edges) - 2)
    n = len(edges) - 1
    sums = np.zeros((n, 12))
    np.add.at(sums, idx, chroma.T)
    cnt = np.bincount(idx, minlength=n).astype(float)
    out = np.zeros((n, 12))
    ok = cnt > 0
    out[ok] = sums[ok] / cnt[ok, None]
    for j in np.flatnonzero(~ok):                    # segment shorter than a hop: nearest frame
        c = 0.5 * (edges[j] + edges[j + 1])
        out[j] = chroma[:, int(np.clip(np.searchsorted(frame_times, c), 0, chroma.shape[1] - 1))]
    return out


# ================================================================ evidence and chord weights


@dataclass
class SegmentState:
    v: np.ndarray            # (n, 12) segment chroma
    r: np.ndarray            # (n, K) Pearson fit
    m: np.ndarray            # (n,) permutation-null median best fit
    c: np.ndarray            # (n, K) excess fit r - m
    Ic: np.ndarray           # (n,) chroma informativeness, 1 - normalized entropy
    S: np.ndarray            # (n, K) eligible (c >= GAMMA)
    status: np.ndarray       # (n,) object array of status strings
    weights: np.ndarray      # (n, K) chord weights; NaN rows where INSUFFICIENT
    margin: np.ndarray       # (n,) best minus second-best Pearson fit


def informativeness(v: np.ndarray) -> np.ndarray:
    p = v / np.clip(v.sum(axis=1, keepdims=True), 1e-300, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)
    return 1.0 - h / np.log(12.0)


def chord_evidence(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n, 12) segment chroma -> (Pearson fit r (n, K), null median m (n,), informativeness Ic (n,))."""
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    vc = v - v.mean(axis=1, keepdims=True)
    vn = np.linalg.norm(vc, axis=1)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        r = np.nan_to_num((vc @ _Tc.T) / (vn[:, None] * _Tn[None, :]))
    m = np.empty(n)
    for a in range(0, n, EVIDENCE_CHUNK):
        b = min(n, a + EVIDENCE_CHUNK)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            rn = np.nan_to_num((vc[a:b] @ _FLAT) / (vn[a:b, None] * _DENOM[None, :]))
        rmax = rn.reshape(b - a, N_PERM, K).max(axis=2)
        rmax.sort(axis=1)
        m[a:b] = np.median(rmax, axis=1)
    return r, m, informativeness(v)


def segment_state(v: np.ndarray) -> SegmentState:
    r, m, Ic = chord_evidence(v)
    c = r - m[:, None]
    S = c >= GAMMA
    has = S.any(axis=1)
    status = np.where(has, STATUS_CHORD, np.where(Ic >= KAPPA, STATUS_LOW, STATUS_INSUFF)).astype(object)
    n = r.shape[0]
    W = np.full((n, K), np.nan)
    ch = has
    if ch.any():
        x = np.where(S[ch], np.maximum(c[ch], 0.0), 0.0)
        W[ch] = x / np.clip(x.sum(axis=1, keepdims=True), 1e-300, None)
    lo = (~has) & (Ic >= KAPPA)
    if lo.any():
        z = r[lo] / TAU
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        W[lo] = e / e.sum(axis=1, keepdims=True)
    rs = np.sort(r, axis=1)
    return SegmentState(np.asarray(v, float), r, m, c, Ic, S, status, W, rs[:, -1] - rs[:, -2])


def segment_compatibility(st: SegmentState) -> Dict[str, np.ndarray]:
    """Per-segment (n, 12) point H, rule band lo/hi and chord-identity spread. NaN rows abstain."""
    W = st.weights
    valid = ~np.isnan(W[:, 0])
    Wz = np.nan_to_num(W)
    H = Wz @ VOCAB.tiers
    lo = Wz @ VOCAB.band_lo
    hi = Wz @ VOCAB.band_hi
    spread = np.zeros_like(H)
    diffuse = np.zeros(W.shape[0], dtype=bool)
    for j in np.flatnonzero(valid):
        strong = np.flatnonzero(W[j] >= IDENTITY_MIN_WEIGHT)
        if strong.size == 0:
            strong = np.argsort(-W[j], kind="stable")[:IDENTITY_DIFFUSE_TOP_N]
            diffuse[j] = True
        pts = np.concatenate([VOCAB.interp_points[k] for k in strong], axis=0)
        spread[j] = pts.max(axis=0) - pts.min(axis=0)
    for a in (H, lo, hi, spread):
        a[~valid] = np.nan
    return {"H": H, "lo": lo, "hi": hi, "spread": spread, "diffuse": diffuse, "valid": valid}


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
    quarter tone (+-50 c) from A440 or when the sung notes sit near +-50 c from
    the tuning-corrected grid.

    Known production issue (ml/experiments/axis1_synthetic_audio_validation/
    repro_tuning_units.py): harmony.build_harmonic_context passes the semitone-unit
    estimate to chroma_cens, whose 36-bin CQT reads it in 1/3-semitone units, so the
    chroma receives only 1/3 of the correction while note segmentation receives all
    of it. Large |offset| therefore also means chroma leakage into neighbouring
    pitch classes; `near_quarter_tone` flags that case too.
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


def _dominant_chord(state: "SegmentState", j: int) -> Optional[Dict[str, Any]]:
    """Top chord hypothesis of the beat segment covering most of the note (reporting only)."""
    if j < 0 or not np.isfinite(state.weights[j][0]):
        return None
    k = int(np.argsort(-state.weights[j], kind="stable")[0])
    return {"chord": VOCAB.names[k], "weight": _f(state.weights[j][k]), "segment_status": str(state.status[j])}


def chord_timeline(salience: np.ndarray, frame_times: np.ndarray, beat_times: np.ndarray, top_n: int = 3) -> List[Dict[str, Any]]:
    """
    Per beat segment: span, tracked or extrapolated beat grid, evidence status and the top
    chord hypotheses with their weights. Diagnostic output; derived from the accompaniment
    chroma only, exactly as score_chord_v1 sees it.
    """
    salience = np.asarray(salience, dtype=float)
    frame_times = np.asarray(frame_times, dtype=float)
    beat_times = np.asarray(beat_times, dtype=float)
    if salience.ndim != 2 or salience.shape[1] == 0 or not np.all(np.isfinite(salience)):
        return []
    edges = beat_segments(frame_times, beat_times)
    st = segment_state(segment_mean_chroma(salience, frame_times, edges))
    out: List[Dict[str, Any]] = []
    for j in range(len(edges) - 1):
        W = st.weights[j]
        top = []
        if np.isfinite(W[0]):
            for k in np.argsort(-W, kind="stable")[:top_n]:
                top.append({"chord": VOCAB.names[k], "weight": _f(W[k]), "pearson_fit": _f(st.r[j, k]),
                            "excess_fit": _f(st.c[j, k]), "eligible": bool(st.S[j, k])})
        tracked = bool(beat_times.size >= 2 and edges[j] >= beat_times[0] - 1e-9 and edges[j + 1] <= beat_times[-1] + 1e-9)
        out.append({"start_s": _f(edges[j]), "end_s": _f(edges[j + 1]), "beat_grid": "tracked" if tracked else "extrapolated",
                    "status": str(st.status[j]), "fit_margin": _f(st.margin[j]), "top": top,
                    "weight_kind": ("excess-fit share" if st.status[j] == STATUS_CHORD else
                                    "softmax(fit/0.02) weight, NOT a probability" if st.status[j] == STATUS_LOW else None)})
    return out


def _wmean(v: np.ndarray, w: np.ndarray) -> Optional[float]:
    ok = np.isfinite(v) & np.isfinite(w)
    if not ok.any() or w[ok].sum() <= 0:
        return None
    return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok]))


INTERPRETATION = (
    "Ordinal index in [0, 1]: duration-weighted expected tier of each sung pitch class under the "
    "chords estimated from the accompaniment (1 chord tone, 2/3 stable extension, 1/3 tension, "
    "0 clash). Theory-derived and not listener-validated; not a percentage; a low value is not by "
    "itself evidence of a mistake; never combine with intonation."
)


def score_chord_v1(
    segments: Sequence[Dict[str, Any]],
    salience: np.ndarray,
    frame_times: np.ndarray,
    beat_times: np.ndarray,
    *,
    tempo_bpm: float = 0.0,
    tuning_cents: float = 0.0,
    has_accompaniment: bool = True,
    context: ContextConfig = ContextConfig(),
    include_debug: bool = False,
    reference_reason: Optional[str] = None,
    chroma_version: Optional[str] = None,
    note_reference_mask: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """
    Score production note segments (list of dicts with start, end, pitch_class,
    target_note, duration_s; core_median_cents optional) against CENS chroma.

    Does NOT mutate `segments`. Returns a JSON-safe dict with `summary`, `notes`,
    `diagnostics`, `config`. Every float is finite or None.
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
    core = np.array([float(s.get("core_median_cents", np.nan)) for s in segs], dtype=float) if n else np.zeros(0)

    salience = np.asarray(salience, dtype=float)
    frame_times = np.asarray(frame_times, dtype=float)
    beat_times = np.asarray(beat_times, dtype=float)
    finite_chroma = salience.ndim == 2 and salience.shape[0] == 12 and salience.shape[1] > 0 and np.all(np.isfinite(salience))

    cfg_out = {
        "method": METHOD_ID, "version": METHOD_VERSION,
        "chord_evidence": "excess fit over a 200-permutation null (experiment 4 M1 / Dchord_Bfb), no context prior",
        "gamma": GAMMA, "kappa": KAPPA, "low_evidence_softmax_tau": TAU, "n_permutations": N_PERM,
        "permutation_seed_base": PERM_SEED_BASE, "vocabulary_sets": K, "qualities": list(QUALITIES),
        "tier_table": "B (experiment 6)", "tier_values": TIER_VALUES.tolist(),
        "identity_spread_min_weight": IDENTITY_MIN_WEIGHT, "identity_diffuse_top_n": IDENTITY_DIFFUSE_TOP_N,
        "context": context.as_dict(),
        "chroma_version": chroma_version,
        "excluded_by_design": ["repetition prior (M3r)", "key prior", "D_key", "chroma blend", "experiment 2 posterior scoring",
                               "STEP_RESOLUTION", "CROSSES_CHANGE", "old SUSPENSION/ANTICIPATION", "ESCAPE", "APPOGGIATURA"],
    }

    tdiag = tuning_diagnostics(tuning_cents, core, dur)

    if not has_accompaniment or not finite_chroma or n == 0:
        reason = ((reference_reason or "no accompaniment (a cappella guard)") if not has_accompaniment
                  else "no usable chroma" if not finite_chroma else "no notes")
        notes_out = [{"index": int(order[i]), "start_s": _f(st[i]), "end_s": _f(en[i]), "duration_s": _f(dur[i]),
                      "pitch_class": int(pc[i]), "pitch_name": PC_NAMES[pc[i]], "scored": False,
                      "evidence_status": STATUS_NO_REFERENCE, "harmonic_compatibility": None, "reason_code": "UNSCORED_NO_HARMONIC_REFERENCE",
                      "rule_band": None, "chord_identity_spread": None, "context": None, "beat_extrapolated_share": None}
                     for i in range(n)]
        return {"summary": {"status": STATUS_NO_REFERENCE, "unscored_reason": reason, "harmonic_compatibility_index": None,
                            "context_adjusted_index": None, "context_enabled": context.enabled,
                            "notes_total": n, "notes_scored": 0, "scored_note_time_share": 0.0 if n else None,
                            "interpretation": INTERPRETATION},
                "notes": notes_out, "diagnostics": {"tuning": tdiag, "beats": None}, "config": cfg_out}

    edges = beat_segments(frame_times, beat_times)
    v = segment_mean_chroma(salience, frame_times, edges)
    state = segment_state(v)
    comp = segment_compatibility(state)

    coo = note_overlaps(edges, st, en)
    H = aggregate(comp["H"], coo, n)                       # (n, 12)
    LO = aggregate(comp["lo"], coo, n)
    HI = aggregate(comp["hi"], coo, n)
    SP = aggregate(comp["spread"], coo, n)
    dom = dominant_segment(coo, n)
    H_after = aggregate(comp["H"], note_overlaps(edges, en, en + CTX_AFTER_WINDOW_S), n)
    # Notes with no local harmonic reference (unaccompanied passage; computed upstream from the
    # stems, not from chord evidence) are unscored, and cannot support a neighbour's context.
    no_ref = np.zeros(n, dtype=bool)
    if note_reference_mask is not None:
        no_ref = ~np.asarray(note_reference_mask, dtype=bool)[order] if n else no_ref
        for arr in (H, LO, HI, SP):
            arr[no_ref] = np.nan

    prev, nxt = melodic_neighbours(st, en)
    codes = context_codes(midi, dur, prev, nxt, H, H_after, context)

    # evidence time shares per note and extrapolation share
    ni, si, ov = coo
    seg_status = state.status
    share = {s_: np.zeros(n) for s_ in (STATUS_CHORD, STATUS_LOW, STATUS_INSUFF)}
    tot = np.zeros(n)
    np.add.at(tot, ni, ov)
    for s_ in share:
        mk = seg_status[si] == s_
        np.add.at(share[s_], ni[mk], ov[mk])
    b_in = beat_times[(beat_times > edges[0]) & (beat_times < edges[-1])]
    tracked = (edges[:-1] >= b_in[0] - 1e-9) & (edges[1:] <= b_in[-1] + 1e-9) if b_in.size >= 2 else np.zeros(len(edges) - 1, bool)
    extra = np.zeros(n)
    mk = ~tracked[si]
    np.add.at(extra, ni[mk], ov[mk])

    idx = np.arange(n)
    sungH = H[idx, pc]
    scored = np.isfinite(sungH)
    ctxH = np.where(codes[idx, pc] > 0, np.maximum(sungH, CTX_LIFT_TO), sungH)

    notes_out: List[Dict[str, Any]] = []
    for i in range(n):
        sh = {k: (float(share[k][i] / tot[i]) if tot[i] > 0 else None) for k in share}
        if no_ref[i]:
            status_i = STATUS_NO_REFERENCE
        elif not scored[i]:
            status_i = STATUS_INSUFF
        else:
            status_i = STATUS_CHORD if share[STATUS_CHORD][i] >= share[STATUS_LOW][i] else STATUS_LOW
        rec: Dict[str, Any] = {
            "index": int(order[i]), "start_s": _f(st[i]), "end_s": _f(en[i]), "duration_s": _f(dur[i]),
            "pitch_class": int(pc[i]), "pitch_name": PC_NAMES[pc[i]], "scored": bool(scored[i]),
            "evidence_status": status_i, "evidence_time_share": sh,
            "harmonic_compatibility": _f(sungH[i]),
            "reason_code": (_tier_reason(float(sungH[i])) if scored[i] else
                            "ABSTAIN_NO_LOCAL_HARMONIC_REFERENCE" if no_ref[i] else "ABSTAIN_UNINFORMATIVE_CHROMA"),
            "rule_band": [_f(LO[i, pc[i]]), _f(HI[i, pc[i]])] if scored[i] else None,
            "chord_identity_spread": _f(SP[i, pc[i]]) if scored[i] else None,
            "context": ({"rule": CONTEXT_RULE_NAMES[int(codes[i, pc[i]])], "adjusted": _f(ctxH[i])}
                        if context.enabled and scored[i] else None),
            "beat_extrapolated_share": float(extra[i] / tot[i]) if tot[i] > 0 else None,
            "dominant_chord": _dominant_chord(state, int(dom[i])) if scored[i] else None,
        }
        if include_debug:
            j = int(dom[i])
            Wj = state.weights[j]
            top: List[Dict[str, Any]] = []
            if j >= 0 and np.isfinite(Wj[0]):
                for k in np.argsort(-Wj, kind="stable")[:3]:
                    top.append({"chord": VOCAB.names[k], "weight": _f(Wj[k]), "pearson_fit": _f(state.r[j, k]),
                                "excess_fit": _f(state.c[j, k]), "eligible": bool(state.S[j, k])})
            rec["debug"] = {
                "dominant_segment": j, "segment_s": [_f(edges[j]), _f(edges[j + 1])] if j >= 0 else None,
                "segment_status": str(seg_status[j]) if j >= 0 else None,
                "weight_kind": ("excess-fit share" if j >= 0 and seg_status[j] == STATUS_CHORD else
                                "softmax(fit/0.02) weight, NOT a probability" if j >= 0 and seg_status[j] == STATUS_LOW else None),
                "top_hypotheses": top, "fit_margin": _f(state.margin[j]) if j >= 0 else None,
                "identity_diffuse": bool(comp["diffuse"][j]) if j >= 0 else None,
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
            "note_time_share_by_nearest_tier": {k: float(sw[mk].sum() / sw.sum()) for k, mk in bins.items()},
            "percentiles_unweighted": {f"p{p}": float(np.percentile(sH, p)) for p in (10, 25, 50, 75, 90)},
        }
    lo_s = LO[idx, pc][scored]
    hi_s = HI[idx, pc][scored]
    sp_s = SP[idx, pc][scored]
    summary = {
        "status": "SCORED" if scored.any() else STATUS_INSUFF,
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
        "scored_note_time_share": float(sw.sum() / total_w) if total_w > 0 else None,
        "note_time_share_by_status": {k: (float(share[k].sum() / tot.sum()) if tot.sum() > 0 else None) for k in share},
        "song_time_share_by_status": {k: float(seg_len[state.status == k].sum() / seg_len.sum()) for k in share},
        "score_distribution": dist,
        "interpretation": INTERPRETATION,
    }
    diagnostics = {
        "beats": beat_diagnostics(frame_times, beat_times, tempo_bpm, edges, st, en),
        "tuning": tdiag,
        "segments": {"n": int(len(edges) - 1), "identity_diffuse_segments": int(comp["diffuse"].sum())},
    }
    return {"summary": summary, "notes": notes_out, "diagnostics": diagnostics, "config": cfg_out}
