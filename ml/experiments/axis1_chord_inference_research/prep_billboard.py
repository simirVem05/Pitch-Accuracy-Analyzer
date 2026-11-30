#!/usr/bin/env python3
"""
McGill Billboard 2.0 -> per-song research cache (Git-ignored) + grouped split.

  frames: Chordino NNLS chroma (bothchroma.csv): cols = time, 12 bass, 12 treble, bins starting at A
          (verified against the annotations: offset 9 maximizes template fit; block 1 peaks on the bass note).
          Stored rotated to C-based order.
  beats:  derived from salami_chords.txt bar lines + metre (a beat-tracker stand-in, NOT chord boundaries):
          each line's bars (x n repeats) share the line's duration evenly by beats; (k/4)-style overrides respected.
  labels: full.lab (Harte, full vocabulary).
Split: groups = normalized (title, artist); groups containing a CASD song -> 'casd'; else
sha256('axis1cir:bb:'+group) -> dev (< 0.6) / heldout.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import common as C

OUT = C.ARCHIVE / "billboard"


def beats_per_bar(metre: str) -> float:
    num, den = (int(x) for x in metre.split("/"))
    if den == 8:
        return num / 3 if num % 3 == 0 else num / 2
    return float(num)


def salami_beats(path: Path):
    lines = [l.rstrip("\n") for l in open(path)]
    metre = "4/4"
    rows = []
    for l in lines:
        if l.startswith("#"):
            m = re.search(r"metre:\s*(\d+/\d+)", l)
            if m:
                metre = m.group(1)
            continue
        if not l.strip():
            continue
        t, _, content = l.partition("\t")
        rows.append((float(t), content, metre))
    beats, bars = [], []
    for i, (t, content, metre) in enumerate(rows):
        if "|" not in content or i + 1 >= len(rows):
            continue
        t_next = rows[i + 1][0]
        first, last = content.index("|"), content.rindex("|")
        bar_tokens = content[first + 1:last].split("|")
        tail = content[last + 1:]
        rep = 1
        m = re.search(r"x(\d+)", tail)
        if m:
            rep = int(m.group(1))
        bpb = []
        for b in bar_tokens:
            mm = re.search(r"\((\d+/\d+)\)", b)
            bpb.append(beats_per_bar(mm.group(1)) if mm else beats_per_bar(metre))
        bpb = bpb * rep
        total = sum(bpb)
        if total <= 0 or t_next <= t:
            continue
        d = (t_next - t) / total
        pos = t
        for nb in bpb:
            bars.append(pos)
            nfull = int(round(nb))
            for k in range(max(nfull, 1)):
                beats.append(pos + k * d * (nb / max(nfull, 1)))
            pos += nb * d
    return np.array(beats), np.array(bars)


def load_lab(path: Path):
    out = []
    for l in open(path):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 3:
            out.append((float(p[0]), float(p[1]), p[2].strip()))
    return out


def segment_refs(edges, lab):
    """majority annotated label per segment and its purity (share of the segment it covers)."""
    labels, purity = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        cover = defaultdict(float)
        for s, e, l in lab:
            o = min(b, e) - max(a, s)
            if o > 0:
                cover[l] += o
        if not cover:
            labels.append("N"); purity.append(0.0); continue
        l, o = max(cover.items(), key=lambda kv: kv[1])
        labels.append(l); purity.append(o / (b - a))
    return labels, np.array(purity)


def seg_means(frames_t, X, edges):
    idx = np.clip(np.searchsorted(edges, frames_t, side="right") - 1, 0, len(edges) - 2)
    inside = (frames_t >= edges[0]) & (frames_t < edges[-1])
    n = len(edges) - 1
    S = np.zeros((n, X.shape[1])); cnt = np.zeros(n)
    np.add.at(S, idx[inside], X[inside]); np.add.at(cnt, idx[inside], 1)
    ok = cnt > 0
    S[ok] /= cnt[ok, None]
    return S, cnt


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    index = {int(r["id"]): r for r in csv.DictReader(open(C.BILLBOARD_INDEX))}
    casd = {json.load(open(f))["file_metadata"]["identifiers"]["bbid"] for f in C.CASD_JAMS.glob("*.jams")}
    norm = lambda s: re.sub(r"\W", "", s.lower())  # noqa: E731
    manifest = {}
    groups = defaultdict(list)
    for d in sorted(C.BILLBOARD.iterdir()):
        sid = int(d.name)
        if not ((d / "full.lab").exists() and (d / "bothchroma.csv").exists() and (d / "salami_chords.txt").exists()):
            continue
        r = index[sid]
        g = norm(r["title"]) + "|" + norm(r["artist"])
        groups[g].append(sid)
        X = np.loadtxt(d / "bothchroma.csv", delimiter=",", usecols=range(1, 26), dtype=np.float64)
        t = X[:, 0]
        bass = np.roll(X[:, 1:13], 9, axis=1)
        treb = np.roll(X[:, 13:25], 9, axis=1)
        beats, bars = salami_beats(d / "salami_chords.txt")
        lab = load_lab(d / "full.lab")
        if beats.size < 8:
            continue
        edges = np.unique(np.concatenate([beats, [beats[-1] + np.median(np.diff(beats))]]))
        edges = edges[(edges >= t[0]) & (edges <= t[-1])]
        Vt, cnt = seg_means(t, treb, edges)
        Vb, _ = seg_means(t, bass, edges)
        refs, purity = segment_refs(edges, lab)
        np.savez_compressed(OUT / f"{sid:04d}.npz", frame_t=t.astype(np.float32), treble=treb.astype(np.float32),
                            bass=bass.astype(np.float32), edges=edges, bars=bars, seg_treble=Vt, seg_bass=Vb,
                            seg_frames=cnt, ref=np.array(refs), purity=purity,
                            lab_start=np.array([a for a, _, _ in lab]), lab_end=np.array([b for _, b, _ in lab]),
                            lab_label=np.array([l for _, _, l in lab]))
        manifest[sid] = {"title": r["title"], "artist": r["artist"], "chart_date": r["chart_date"], "group": g,
                         "n_beats": int(len(edges) - 1), "duration_s": float(t[-1])}
    for g, ids in groups.items():
        split = "casd" if any(i in casd for i in ids) else ("dev" if C.stable_hash01("axis1cir:bb:" + g) < 0.6 else "heldout")
        for i in ids:
            if i in manifest:
                manifest[i]["split"] = split
    counts = defaultdict(int)
    for m in manifest.values():
        counts[m["split"]] += 1
    json.dump({"rule": __doc__.split("Split:")[1].strip(), "counts": counts, "songs": manifest},
              open(OUT / "manifest.json", "w"), indent=1)
    C.dump("billboard_split.json", {"rule": __doc__.split("Split:")[1].strip(), "counts": counts,
                                    "groups": {s: sorted({m["group"] for m in manifest.values() if m["split"] == s}).__len__()
                                               for s in counts},
                                    "ids": {s: sorted(int(k) for k, m in manifest.items() if m["split"] == s) for s in counts}})
    print(dict(counts), len(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
