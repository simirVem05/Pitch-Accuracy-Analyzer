# Bass-aware chord inference (Axis 1 research, 2026-11-30)

Research only: no production file was changed. Start with `summary.md`, then `ablation_results.md` and
`proposed_final_algorithm.md`. The protocol and its deviations are in `research_protocol.md`.

**Code:** `ml/experiments/axis1_bass_aware_inference/`. It reuses the previous study's modules
(`ml/experiments/axis1_chord_inference_research/`) read-only.

| script | role |
|---|---|
| `bass_annotation_analysis.py` | bass vs annotated chord statistics |
| `bass_suite.py` | renders the controlled bass suite (20 conditions × 2 variants) and separates with Demucs |
| `p2_render.py` | P2: 48 POP909 pieces with a constructed bass line, separated with Demucs |
| `bass_extract.py`, `extraction_eval.py`, `extraction_summary.py` | bass extractors and frame metrics |
| `bassagg.py`, `bass_aggregation.py` | per-beat bass aggregation (dev) |
| `features.py` | production harmonic context and beat segments per recording |
| `bassinf.py` | the bass-aware interpretation model and forward–backward |
| `exp.py`, `select_cfg.py` | harness, metrics, cluster bootstrap, staged dev grids |
| `audio_select.py`, `bb_select.py`, `add_pyin_variant.py` | dev selection and freezing |
| `eval_frozen.py`, `summarize_eval.py`, `calib_eval.py` | one-time evaluation and summaries |
| `chord_scoring_dev.py` | descriptive dev comparison of bass models |
| `vocal_independence_bass.py` | vocal variants, clean and Demucs |
| `paradise_bass.py` | Paradise diagnostic |

**Outputs.**
- Small results are tracked in `results/`.
- Bulky outputs (audio, stems, features, extraction tracks, full evaluation records) are in the Git-ignored
  `data/experiment_archives/axis1_bass_aware_inference/`.

## Reproducing

Run from `ml/experiments/axis1_bass_aware_inference/` with the project venv, in this order:

```
python bass_annotation_analysis.py
python bass_suite.py
python p2_render.py
python features.py suite
python features.py p2
python extraction_eval.py suite        # likewise for p2, synth27 and guitarset
python extraction_summary.py
python bass_aggregation.py
python bb_select.py
python audio_select.py
python add_pyin_variant.py
python eval_frozen.py bs_eval          # likewise for p2_eval, bb_co and bb_heldout
python summarize_eval.py
python calib_eval.py
python vocal_independence_bass.py render
python vocal_independence_bass.py analyze
python paradise_bass.py
python chord_scoring_dev.py
```

**The evaluation sets are consumed:** BS eval, P2 eval and BB-CO were each opened once. Re-running `eval_frozen.py`
reproduces the same numbers, but don't use those sets for further selection.
