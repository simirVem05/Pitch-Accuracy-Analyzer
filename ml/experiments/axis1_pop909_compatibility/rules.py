"""
Vectorized versions of experiment 6's textbook classifier and context rules (verified equal to
melodic_context.textbook / revised_rules on samples by verify_against_exp6), plus the candidate variants
of this experiment. Everything operates on (notes, 12 candidate pitch classes).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (HERE, EXP / "axis1_compatibility_logic", EXP / "axis1_chord_compatibility"):
    sys.path.insert(0, str(p))
import compat_rules as CR  # noqa: E402
import chord_model as M  # noqa: E402

SUP, CAND, LIFT = M.CTX["supported"], M.CTX["candidate_below"], M.CTX["lift_to"]
PCS = np.arange(12)
TB_CODES = ["CT", "PT", "NT", "SUS", "RET", "ANT", "APP", "ESC", "UNEXPLAINED"]


def tier_vectors(blocks: Dict, idx) -> np.ndarray:
    """(n_blocks, 12) tier vectors of the bass-informed interpretation; NaN rows for out-of-vocabulary blocks."""
    out = np.full((len(blocks["start"]), 12), np.nan)
    for j, (q, r) in enumerate(zip(blocks["q"], blocks["root"])):
        if q:
            out[j] = CR.tier_vec(idx, q, int(r))
    return out


def window_H(blocks: Dict, TV: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overlap-weighted tier vectors over [a, b); NaN when < 50% of the window is covered by in-vocabulary chords."""
    n = len(a)
    out = np.full((n, 12), np.nan)
    bs, be = blocks["start"], blocks["end"]
    ok = ~np.isnan(TV[:, 0]) if len(TV) else np.zeros(0, bool)
    for i in range(n):
        x, y = a[i], b[i]
        if y <= x:
            continue
        j = int(np.searchsorted(be, x, side="right"))
        acc, tot = np.zeros(12), 0.0
        while j < len(bs) and bs[j] < y:
            o = min(y, be[j]) - max(x, bs[j])
            if o > 0 and ok[j]:
                acc += o * TV[j]
                tot += o
            j += 1
        if tot >= 0.5 * (y - x):
            out[i] = acc / tot
    return out


def cand_midi(midi: np.ndarray) -> np.ndarray:
    pc = midi % 12
    return midi[:, None] + ((PCS[None, :] - pc[:, None] + 6) % 12 - 6)


def _neigh(T, key):
    idx = T[key]
    has = idx >= 0
    safe = np.where(has, idx, 0)
    return has, safe


def textbook(T: Dict) -> np.ndarray:
    """(n, 12) textbook class index into TB_CODES (experiment 6 definitions; support = chord tones at midpoint)."""
    n = len(T["midi"])
    m = cand_midi(T["midi"])
    pcs = T["mid_pcs"]
    hp, ip = _neigh(T, "prev")
    hn, inx = _neigh(T, "next")
    pm, nm = T["midi"][ip], T["midi"][inx]
    pct = hp & pcs[ip, T["midi"][ip] % 12] & (T["mid_block"][ip] >= 0)
    nct = hn & pcs[inx, T["midi"][inx] % 12] & (T["mid_block"][inx] >= 0)
    chord_change_prev = np.array([not np.array_equal(pcs[ip[i]], pcs[i]) for i in range(n)])
    chord_change_next = np.array([not np.array_equal(pcs[inx[i]], pcs[i]) for i in range(n)])
    dp = m - pm[:, None]
    dn = nm[:, None] - m
    step = lambda d: (np.abs(d) >= 1) & (np.abs(d) <= 2)  # noqa: E731
    leap = lambda d: np.abs(d) >= 3  # noqa: E731
    P_, N_ = pct[:, None], nct[:, None]
    HP, HN = hp[:, None], hn[:, None]
    ct = pcs & (T["mid_block"] >= 0)[:, None]
    PT = P_ & N_ & step(dp) & step(dn) & (np.sign(dp) == np.sign(dn))
    NT = P_ & N_ & step(dp) & step(dn) & (nm == pm)[:, None]
    SUSR = HP & P_ & (m == pm[:, None]) & chord_change_prev[:, None] & N_ & step(dn)
    ANT = HN & (m == nm[:, None]) & N_ & chord_change_next[:, None]
    APP = HP & leap(dp) & N_ & step(dn) & (np.sign(dn) != np.sign(dp))
    ESC = P_ & step(dp) & N_ & leap(dn) & (np.sign(dn) != np.sign(dp))
    # first match wins in TB_CODES order
    res = np.full((n, 12), 8)
    done = np.zeros((n, 12), bool)
    for c, mk in enumerate([ct, PT, NT, SUSR & (dn < 0), SUSR & (dn > 0), ANT, APP, ESC]):
        sel = mk & ~done
        res[sel] = c
        done |= mk
    res[(T["mid_block"] < 0)] = -1                                   # no chord at the note: unclassifiable
    return res


def context(T: Dict, Hin: np.ndarray, Hafter: np.ndarray, beat_s: float, pn_limit_beats: Optional[float] = None,
            include_app: bool = False, include_esc: bool = False, esc_limit_beats: Optional[float] = None) -> np.ndarray:
    """
    Context codes (n, 12) as small ints: 0 none, 1 PASSING, 2 NEIGHBOR, 3 SUSPENSION, 4 APPOGGIATURA, 5 ANTICIPATION, 6 ESCAPE.
    Experiment 6 final D when pn_limit_beats is None (0.35 s), include_app=False. beat_s = seconds per beat at the assumed tempo.
    include_app=True reproduces experiment 6's revised_rules exactly (for verification).
    """
    n = len(T["midi"])
    m = cand_midi(T["midi"])
    hp, ip = _neigh(T, "prev")
    hn, inx = _neigh(T, "next")
    sungH = Hin[np.arange(n), T["midi"] % 12]
    sungH = np.where(np.isnan(sungH), -1, sungH)
    pok = hp & (sungH[ip] >= SUP)
    nok = hn & (sungH[inx] >= SUP)
    dur_s = T["dur"] * beat_s
    pm, nm = T["midi"][ip], T["midi"][inx]
    dp = m - pm[:, None]
    dn = nm[:, None] - m
    step = lambda d: (np.abs(d) >= 1) & (np.abs(d) <= 2)  # noqa: E731
    short = (dur_s <= M.CTX["short_embellish_s"] + 1e-9) if pn_limit_beats is None else (T["dur"] <= pn_limit_beats + 1e-9)
    res_ok = dur_s <= M.CTX["resolution_max_s"] + 1e-9
    ant_ok = dur_s <= M.CTX["anticipation_max_s"] + 1e-9
    P_, N_, S_ = pok[:, None], nok[:, None], short[:, None]
    cand = np.nan_to_num(Hin, nan=1.0) < CAND
    rules = [(1, S_ & P_ & N_ & step(dp) & step(dn) & (np.sign(dp) == np.sign(dn))),
             (2, S_ & P_ & N_ & step(dp) & step(dn) & (nm == pm)[:, None]),
             (3, res_ok[:, None] & hp[:, None] & (m == pm[:, None]) & P_ & N_ & step(dn) & (dn < 0))]
    if include_app:
        rules.append((4, res_ok[:, None] & N_ & step(dn) & ((~hp)[:, None] | ((np.abs(dp) >= 3) & (np.sign(dn) != np.sign(dp))))))
    rules.append((5, ant_ok[:, None] & hn[:, None] & (m == nm[:, None]) & N_ & (np.nan_to_num(Hafter, nan=0.0) >= SUP)))
    if include_esc:
        lim = (T["dur"] <= esc_limit_beats + 1e-9) if esc_limit_beats is not None else short
        rules.append((6, lim[:, None] & P_ & N_ & step(dp) & (np.abs(dn) >= 3) & (np.sign(dn) != np.sign(dp))))
    out = np.zeros((n, 12), dtype=np.int8)
    done = ~cand
    for c, mk in rules:
        sel = mk & ~done
        out[sel] = c
        done |= mk
    return out


def verify_against_exp6(T: Dict, blocks: Dict, idx) -> Dict:
    """Run experiment 6's loop implementations on one piece (seconds = beats * 0.6) and compare."""
    import melodic_context as MC
    chords = [(float(a) * 0.6, float(b) * 0.6, int(r), str(q)) for a, b, r, q in zip(blocks["start"], blocks["end"], blocks["root"], blocks["q"]) if q]
    if len(chords) != len(blocks["start"]):
        return {"skipped": "out-of-vocabulary chord present"}
    st, en = T["on"] * 0.6, T["off"] * 0.6
    tup = [(a, b, int(mm)) for a, b, mm in zip(st, en, T["midi"])]
    W = MC.windows(chords, st, en, idx)
    _, code6 = MC.revised_rules(st, en, T["midi"], W)
    TV = tier_vectors(blocks, idx)
    Hin = window_H(blocks, TV, T["on"], T["off"])
    Haf = window_H(blocks, TV, T["off"], T["off"] + 0.5 / 0.6)
    mine = context(T, Hin, Haf, beat_s=0.6, include_app=True)
    names = {0: "", 1: "PASSING", 2: "NEIGHBOR", 3: "SUSPENSION", 4: "APPOGGIATURA", 5: "ANTICIPATION"}
    mine_s = np.vectorize(names.get)(mine)
    ok = ~np.isnan(Hin[:, 0])
    tb6 = np.array([[MC.textbook(tup, chords, i, int(cm)) for cm in cand_midi(T["midi"])[i]] for i in range(len(tup))])
    tbm = np.array(TB_CODES + ["NONE"])[textbook(T)]
    return {"notes": int(ok.sum()), "context_mismatch": int(np.sum((mine_s != code6)[ok])), "textbook_mismatch": int(np.sum((tbm != tb6)[ok]))}
