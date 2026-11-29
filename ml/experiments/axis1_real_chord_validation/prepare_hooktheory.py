"""
Hooktheory TheoryTabs -> our timeline, aligned using ONLY the saved vocal pitch track and the tab melody
(never the instrumental chroma), then written in the annotation-CSV format (protocol.md, "Recording identity").

Usage, from the repo root:
    venv/bin/python -I ml/experiments/axis1_real_chord_validation/prepare_hooktheory.py
Reads   data/experiment_archives/axis1_real_chord_validation/sources/Hooktheory.json.gz (SHA-256 checked)
Writes  data/experiment_archives/axis1_real_chord_validation/hooktheory_aligned.csv  (CC BY-NC-SA 3.0 derivative)
        ml/experiments/axis1_real_chord_validation/alignment.json
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import validate_annotations as VA  # noqa: E402

MAIN = REPO / "data" / "main_data"
ARCH = REPO / "data" / "experiment_archives" / "axis1_real_chord_validation"
SRC = ARCH / "sources" / "Hooktheory.json.gz"
SRC_SHA = "917b7cd58f5f4e07d6c36acf7bfad958c99ee05472dab3555399141094698e0c"
DT = 0.02
MIN_SCORE, DISTINCT, DRIFT_MAX, RANGE_PAD = 0.30, 1.5, 0.15, 3.0

# our song_id -> (hooktheory artist slug, song slug), from the coverage search in annotation_sources.md
MAPPING = {
    "ariana_grande_into_you_official_video": ("ariana-grande", "into-you"), "demi_lovato_stone_cold_audio_only": ("demi-lovato", "stone-cold"),
    "i_have_nothing": ("whitney-houston", "i-have-nothing"), "you_raise_me_up": ("josh-groban", "you-raise-me-up"),
    "billiejean_mj_full_song": ("michael-jackson", "billie-jean"), "black_beatles": ("rae-sremmurd", "black-beatles"),
    "gotye_somebody_that_i_used_to_know_2015_remaster": ("gotye", "somebody-that-i-used-to-know"),
    "kelly_clarkson_because_of_you_audio": ("kelly-clarkson", "because-of-you"), "kacey_musgraves_rainbow_official_audio": ("kacey-musgraves", "rainbow"),
    "mariah_carey_all_i_want_for_christmas_is_you": ("mariah-carey", "all-i-want-for-christmas-is-you"),
    "post_malone_swae_lee_sunflower_spider_man_into_the_spider_verse": ("post-malone", "sunflower"),
    "paramore_the_only_exception_audio": ("paramore", "the-only-exception"), "miley_cyrus_party_in_the_u_s_a_audio": ("miley-cyrus", "party-in-the-usa"),
    "ne_yo_so_sick": ("ne-yo", "so-sick"), "norah_jones_don_t_know_why": ("norah-jones", "dont-know-why"), "one_dance_drake_full_song": ("drake", "one-dance"),
    "jeff_buckley_hallelujah": ("jeff-buckley", "hallelujah"), "love_of_my_life": ("queen", "love-of-my-life"),
    "justin_bieber_baby_ft_ludacris": ("justin-bieber", "baby"), "if_i_ain_t_got_you_alicia_keys_hq_audio": ("alicia-keys", "if-i-aint-got-you"),
    "adele_hello": ("adele", "hello"), "bruno_mars_when_i_was_your_man_audio": ("bruno-mars", "when-i-was-your-man"),
    "christina_aguilera_hurt_audio": ("christina-aguilera", "hurt"), "lady_gaga_million_reasons_official_audio": ("lady-gaga", "million-reasons"),
    "don_t": ("ed-sheeran", "dont"), "the_weeknd_starboy_audio_ft_daft_punk": ("the-weeknd", "starboy"),
    "luis_fonsi_despacito_lyrics_lyric_video_ft_daddy_yankee": ("luis-fonsi", "despacito"), "marc_anthony_ahora_quien_cover_audio_video": ("marc-anthony", "ahora-quien"),
    "wild_thoughts": ("dj-khaled-ft-rihanna-and-bryson-tiller", "wild-thoughts"), "work_rihanna_full_song": ("rihanna", "work"),
    "tame_impala_let_it_happen_official_audio": ("tame-impala", "let-it-happen"),
}
MODE_OF = {(2, 2, 1, 2, 2, 2): "major", (2, 1, 2, 2, 1, 2): "minor", (2, 1, 2, 2, 2, 1): "dorian", (1, 2, 2, 2, 1, 2): "phrygian",
           (2, 2, 2, 1, 2, 2): "lydian", (2, 2, 1, 2, 2, 1): "mixolydian", (1, 2, 2, 1, 2, 2): "locrian", (2, 1, 2, 2, 1, 3): "harmonic_minor"}
DEGNAME = {0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5", 8: "#5", 9: "6", 10: "b7", 11: "7"}
QUAL_HARTE = {"maj": "maj", "min": "min", "dim": "dim", "aug": "aug", "sus2": "sus2", "sus4": "sus4", "power": "5", "dom7": "7", "maj7": "maj7",
              "min7": "min7", "hdim7": "hdim7"}
OOV_NAMES = {(4, 3, 7): "add9", (3, 4, 7): "madd9", (5, 2, 3): "7sus4", (3, 4, 3, 4): "min9", (4, 3, 4, 3): "maj9", (4, 3, 3, 4): "9",
             (3, 3, 3): "dim7", (3, 4, 4): "minmaj7", (4, 3, 2): "6", (3, 4, 2): "min6", (2, 5, 3): "7sus2", (2, 5, 4): "maj7sus2"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def beat_to_time_fn(al: Dict) -> Tuple[callable, str]:
    kind = "refined" if al.get("refined") else "user"
    b = np.asarray(al[kind]["beats"], float)
    t = np.asarray(al[kind]["times"], float)

    def f(x):
        x = np.asarray(x, float)
        y = np.interp(x, b, t)
        lo, hi = x < b[0], x > b[-1]
        if len(b) >= 2:
            y = np.where(lo, t[0] + (x - b[0]) * (t[1] - t[0]) / (b[1] - b[0]), y)
            y = np.where(hi, t[-1] + (x - b[-1]) * (t[-1] - t[-2]) / (b[-1] - b[-2]), y)
        return y
    return f, kind


def vocal_pc(song: str) -> Tuple[np.ndarray, float, float]:
    with np.load(MAIN / song / "harmony.npz", allow_pickle=False) as z:
        vt = z["vocal_frame_times_s"].astype(float)
        f0 = z["vocal_f0_hz"].astype(float)
        vm = z["vocal_voiced_mask"].astype(bool)
        tun = float(z["tuning_offset_semitones"])
    pc = np.full(vt.size, -1)
    ok = vm & np.isfinite(f0) & (f0 > 0)
    pc[ok] = np.round(69 + 12 * np.log2(f0[ok] / 440.0) - tun).astype(int) % 12
    assert np.allclose(np.diff(vt), DT, atol=1e-6), "vocal grid is not 20 ms"
    return pc, float(vt[0]), float(vt[-1])


def melody_grid(tab: Dict, b2t) -> Tuple[np.ndarray, float]:
    mel = tab["annotations"].get("melody") or []
    on = b2t([m["onset"] for m in mel])
    off = b2t([m["offset"] for m in mel])
    t0 = float(on.min())
    n = int(np.ceil((off.max() - t0) / DT)) + 1
    g = np.full(n, -1)
    for a, b, m in zip(on, off, mel):
        i0, i1 = int(round((a - t0) / DT)), int(round((b - t0) / DT))
        g[i0:max(i1, i0 + 1)] = int(m["pitch_class"]) % 12
    return g, t0


def corr_counts(V: np.ndarray, Mg: np.ndarray, shift_pc: int = 0) -> np.ndarray:
    """counts[d] = #frames k with Mg[k] >= 0 and V[k + d] == (Mg[k] + shift) % 12, for d = 0 .. len(V) - len(Mg)."""
    n = V.size - Mg.size + 1
    out = np.zeros(max(n, 0))
    if n <= 0:
        return out
    for p in range(12):
        a = (V == p).astype(float)
        b = (Mg >= 0) & (((Mg + shift_pc) % 12) == p)
        if b.any():
            out += np.rint(fftconvolve(a, b[::-1].astype(float), mode="valid"))
    return out


def main() -> int:
    if sha256(SRC) != SRC_SHA:
        raise SystemExit("Hooktheory source hash mismatch")
    D = json.load(gzip.open(SRC, "rt"))
    by_slug: Dict[Tuple[str, str], List[str]] = {}
    for k, v in D.items():
        by_slug.setdefault((v["hooktheory"]["artist"], v["hooktheory"]["song"]), []).append(k)
    audit: Dict[str, Dict] = {}
    rows: List[Dict] = []
    for song, slug in MAPPING.items():
        meta = json.loads((MAIN / song / "metadata.json").read_text())
        D_ours = float(meta["duration_s"])
        V, v0, v1 = vocal_pc(song)
        tabs = sorted(by_slug.get(slug, []))
        A: Dict = {"hooktheory_slug": list(slug), "duration_ours": D_ours, "tabs": {}, "groups": {}}
        groups: Dict[str, List[str]] = {}
        for tid in tabs:
            tab = D[tid]
            info = {"tags": tab["tags"], "annotators": tab["hooktheory"]["annotators"], "url": tab["hooktheory"]["urls"]["song"],
                    "youtube": (tab.get("youtube") or {}).get("id"), "yt_duration": (tab.get("youtube") or {}).get("duration"),
                    "n_harmony": len(tab["annotations"].get("harmony") or []), "n_melody": len(tab["annotations"].get("melody") or [])}
            reason = None
            if not info["n_harmony"]:
                reason = "no harmony"
            elif not info["n_melody"]:
                reason = "no melody (cannot align without chroma)"
            elif not info["youtube"] or not info["yt_duration"] or not tab.get("alignment"):
                reason = "no YouTube alignment"
            elif "TEMPO_CHANGES" in tab["tags"] and not tab["alignment"].get("refined"):
                reason = "TEMPO_CHANGES with user alignment only"
            info["excluded_before_alignment"] = reason
            A["tabs"][tid] = info
            if reason is None:
                groups.setdefault(info["youtube"], []).append(tid)
        for yt, tids in groups.items():
            D_yt = float(A["tabs"][tids[0]]["yt_duration"])
            lo_r = min(0.0, D_ours - D_yt) - RANGE_PAD
            hi_r = max(0.0, D_ours - D_yt) + RANGE_PAD
            per = {}
            for tid in tids:
                b2t, kind = beat_to_time_fn(D[tid]["alignment"])
                Mg, t0 = melody_grid(D[tid], b2t)
                cnt = corr_counts(V, Mg)                      # d index: our frame = k + d, our time = v0 + (k + d)*DT
                # offset delta for index d: our time of melody frame 0 = v0 + d*DT = t0 + delta
                deltas = v0 + np.arange(cnt.size) * DT - t0
                per[tid] = {"kind": kind, "Mg": Mg, "t0": t0, "cnt": cnt, "deltas": deltas, "nmel": int((Mg >= 0).sum()), "b2t": b2t}
            # common delta grid (all tabs must fit) intersected with the duration-based range
            lo = max([lo_r] + [p["deltas"][0] for p in per.values()])
            hi = min([hi_r] + [p["deltas"][-1] for p in per.values()])
            G = {"youtube": yt, "tabs": tids, "range": [lo_r, hi_r], "fit_range": [lo, hi]}
            if hi <= lo:
                G["accepted"] = False
                G["reason"] = "no offset keeps every tab inside our recording within the duration-based range"
                A["groups"][yt] = G
                for tid in tids:
                    A["tabs"][tid].update({"accepted": False, "reason": G["reason"]})
                continue
            grid = np.round(np.arange(lo, hi + 1e-9, DT), 4)
            tot = np.zeros(grid.size)
            nm = 0
            for p in per.values():
                idx = np.clip(np.round((grid - p["deltas"][0]) / DT).astype(int), 0, p["cnt"].size - 1)
                p["on_grid"] = p["cnt"][idx]
                tot += p["on_grid"]
                nm += p["nmel"]
            score = tot / max(nm, 1)
            j = int(np.argmax(score))
            dstar = float(grid[j])
            far = np.abs(grid - dstar) >= 0.5
            second = float(score[far].max()) if far.any() else 0.0
            G.update({"delta_star": dstar, "group_score": float(score[j]), "second_peak_score": second,
                      "second_peak_delta": float(grid[far][np.argmax(score[far])]) if far.any() else None,
                      "distinct_ratio": float(score[j] / second) if second > 0 else float("inf")})
            A["groups"][yt] = G
            for tid, p in per.items():
                info = A["tabs"][tid]
                k_on = int(round((dstar - p["deltas"][0]) / DT))
                s_tab = float(p["cnt"][k_on] / max(p["nmel"], 1))
                # transposition check at delta*
                trans = []
                for s in range(12):
                    seg = V[k_on:k_on + p["Mg"].size]
                    m = p["Mg"] >= 0
                    trans.append(float(np.mean(seg[m] == (p["Mg"][m] + s) % 12)) if seg.size == p["Mg"].size else 0.0)
                best_s = int(np.argmax(trans))
                # drift: halves, local search within +-0.5 s
                half = p["Mg"].size // 2
                offs = []
                for part in (slice(0, half), slice(half, None)):
                    Mh = np.full(p["Mg"].size, -1)
                    Mh[part] = p["Mg"][part]
                    best, bd = -1, None
                    for dd in range(-25, 26):
                        kk = k_on + dd
                        if kk < 0 or kk + Mh.size > V.size:
                            continue
                        seg = V[kk:kk + Mh.size]
                        mm = Mh >= 0
                        sc = np.sum(seg[mm] == Mh[mm])
                        if sc > best:
                            best, bd = sc, dd
                    offs.append(bd * DT if bd is not None else None)
                drift = abs(offs[0] - offs[1]) if None not in offs else None
                # audit: shifted tab beats vs our saved beats
                with np.load(MAIN / song / "harmony.npz", allow_pickle=False) as z:
                    our_beats = z["beat_times_s"].astype(float)
                nb = int(D[tid]["annotations"]["num_beats"])
                tb = p["b2t"](np.arange(nb + 1)) + dstar
                tb = tb[(tb > 0) & (tb < D_ours)]
                bd_med = float(np.median(np.min(np.abs(tb[:, None] - our_beats[None, :]), axis=1))) if tb.size and our_beats.size else None
                tab_period = float(np.median(np.diff(p["b2t"](np.arange(nb + 1))))) if nb > 1 else None
                our_period = float(np.median(np.diff(our_beats))) if our_beats.size > 2 else None
                checks = {"a_transposition_zero_best": best_s == 0, "b_score_ge_0.30": s_tab >= MIN_SCORE,
                          "c_peak_distinct_ge_1.5": G["distinct_ratio"] >= DISTINCT, "d_drift_le_0.15s": drift is not None and drift <= DRIFT_MAX + 1e-9}
                info.update({"alignment_kind": p["kind"], "tab_score": s_tab, "best_transposition": best_s, "transposition_scores": trans,
                             "half_offsets": offs, "drift_s": drift, "melody_frames": p["nmel"], "median_beat_distance_s": bd_med,
                             "tab_beat_period_s": tab_period, "our_beat_period_s": our_period, "checks": checks, "accepted": all(checks.values()),
                             "span_ours_s": [float(p["t0"] + dstar), float(p["t0"] + dstar + p["Mg"].size * DT)]})
                if not info["accepted"]:
                    info["reason"] = "failed " + ", ".join(k for k, ok in checks.items() if not ok)
                    continue
                # convert harmony and keys to rows on our timeline
                ann = D[tid]["annotations"]
                keys = sorted(ann.get("keys") or [], key=lambda k: k["beat"])

                def key_at(beat):
                    kk = [k for k in keys if k["beat"] <= beat + 1e-9]
                    k = kk[-1] if kk else (keys[0] if keys else None)
                    if not k:
                        return ""
                    mode = MODE_OF.get(tuple(k["scale_degree_intervals"]))
                    return f"{VA.PC_NAME[k['tonic_pitch_class'] % 12]}:{mode}" if mode else ""
                for h in ann["harmony"]:
                    root = int(h["root_pitch_class"]) % 12
                    ivs = tuple(int(x) for x in h["root_position_intervals"])
                    cum = np.cumsum((0,) + ivs) % 12
                    iv_set = frozenset(int(x) for x in cum)
                    q = VA.VOCAB_QUALITY.get(iv_set)
                    if not ivs:
                        label = f"{VA.PC_NAME[root]}:(1)"
                    elif q:
                        label = f"{VA.PC_NAME[root]}:{QUAL_HARTE[q]}"
                    else:
                        label = f"{VA.PC_NAME[root]}:(" + ",".join(DEGNAME[i] for i in sorted(iv_set) if i != 0) + ")"
                    a_t = float(p["b2t"](h["onset"]) + dstar)
                    b_t = float(p["b2t"](h["offset"]) + dstar)
                    if b_t <= 0 or a_t >= D_ours:
                        continue
                    rows.append({"song_id": song, "start_s": f"{max(a_t, 0.0):.3f}", "end_s": f"{min(b_t, D_ours):.3f}", "chord_label": label,
                                 "uncertainty": "unverified", "source": "hooktheory", "annotator": "+".join(info["annotators"]), "segment_id": tid,
                                 "key": key_at(h["onset"]),
                                 "original_label": f"root_pc={root};intervals={'-'.join(map(str, ivs))};inversion={h.get('inversion', 0)};name={OOV_NAMES.get(ivs, q or 'other')}",
                                 "notes": f"tab {tid}; delta={dstar:+.2f}s; {p['kind']} alignment; key_changes_in_tab={len(keys) - 1}"})
        audit[song] = A
    ARCH.mkdir(parents=True, exist_ok=True)
    out_csv = ARCH / "hooktheory_aligned.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=VA.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    res = {"source": {"file": str(SRC.relative_to(REPO)), "sha256": SRC_SHA, "license": "CC BY-NC-SA 3.0"},
           "criteria": {"min_score": MIN_SCORE, "distinct_ratio": DISTINCT, "drift_max_s": DRIFT_MAX, "range_pad_s": RANGE_PAD, "grid_s": DT},
           "output_csv": {"path": str(out_csv.relative_to(REPO)), "sha256": sha256(out_csv), "rows": len(rows)}, "songs": audit}
    (HERE / "alignment.json").write_text(json.dumps(res, indent=1, default=lambda o: None) + "\n")
    acc = [(s, t) for s, A in audit.items() for t, i in A["tabs"].items() if i.get("accepted")]
    print(f"tabs considered {sum(len(A['tabs']) for A in audit.values())}, accepted {len(acc)} in {len({s for s, _ in acc})} songs; rows {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
