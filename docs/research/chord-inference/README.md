# Axis 1 chord-inference research (2026-11-29)

How to infer plausible chords from instrumental information and weight them, for the harmonic-fit expectation
H(n,t) = Σ w_i(t) · compat(n, c_i). Production is unchanged. Start with `summary.md`, then `proposed_algorithm.md`.

| report | contents |
|---|---|
| `summary.md` | findings and recommendation in one page |
| `research_protocol.md` | splits, metrics, candidates, selection rules (written before results) + deviations |
| `dataset_audit.md` | CASD, Billboard, GuitarSet, POP909: contents, provenance, licences, overlaps, what each can answer |
| `literature_review.md` | published work on chroma, templates, HMMs, bass/key context, learned ACE, subjectivity, calibration |
| `casd_expert_ambiguity.md` | expert agreement, disagreement taxonomy, compatibility impact, weights vs expert mixtures |
| `guitarset_chroma_evaluation.md` | what chroma preserves on real guitar audio; representation × window; incomplete chords |
| `mcgill_billboard_analysis.md` | pop harmony statistics; recognition and context on NNLS chroma; weak thirds |
| `pop909_accompaniment_analysis.md` | accompaniment-only reconstruction: symbolic upper bound vs rendered audio |
| `chroma_representation_comparison.md` | cross-dataset representation verdict; why Pearson favours power chords |
| `chord_weighting_analysis.md` | overconfidence, the evidence gate, calibration vs compatibility error |
| `temporal_and_global_context.md` | HMM marginals, key priors vs placebos, repetition |
| `bass_and_incomplete_chords.md` | absent vs weak thirds; bass as a root prior |
| `compatibility_vector_evaluation.md` | 12-pc compatibility errors by tier; which recognition errors matter |
| `vocal_independence_analysis.md` | constant instrumental, varied vocal: clean stems and Demucs |
| `ablation_results.md` | the cross-dataset held-out table (generated) |
| `paradise_comparison.md` | diagnostic re-scoring of Paradise with the candidates |
| `proposed_algorithm.md` | revised architecture, ranked improvements |
| `limitations.md` | what the evidence does not support |
| `_generated_heldout_tables.md` | machine-generated table (do not edit) |

## Reproduce

Code: `ml/experiments/axis1_chord_inference_research/` (needs the external datasets at the paths in `common.py`).

```bash
cd ml/experiments/axis1_chord_inference_research
source ../../../venv/bin/activate
python prep_billboard.py && python pop909_prep.py && python guitarset_prep.py        # caches (Git-ignored)
python casd_ambiguity.py && python casd_align.py                                      # CASD annotation analysis
python bb_harmony_stats.py
python bb_stage.py select beats && python bb_context_checks.py && python bb_missing_third.py   # Billboard dev
python pop909_experiments.py analyze && python pop909_experiments.py select aud_cens && python pop909_experiments.py select sym_both
python guitarset_experiments.py fidelity && python guitarset_experiments.py select && python guitarset_context.py
# held-out, once each (scripts refuse to overwrite an existing held-out result):
python bb_stage.py heldout beats && cp results/bb_frozen_beats.json results/bb_frozen_grid05.json && python bb_stage.py heldout grid05
python pop909_experiments.py heldout aud_cens && python pop909_experiments.py heldout sym_both
python guitarset_experiments.py heldout
python casd_weights.py beats
python vocal_independence.py                          # renders + real Demucs
python posthoc_evidence.py && python paradise_diagnostic.py && python summarize.py
```

Small JSON results: `ml/experiments/axis1_chord_inference_research/results/` (`billboard_dev_probe.json` and
`billboard_dev_ablation_beats.json` are the first exploratory dev pass, superseded by `bb_select_beats.json`). Bulky outputs (caches, per-song
metrics, renders, Paradise timelines): `data/experiment_archives/axis1_chord_inference_research/` (Git-ignored).
External data: `Research-PAL/` (read-only originals), `Research-PAL-downloads/GuitarSet/` (official Zenodo
download), `Research-PAL-work/billboard/` (extracted archives).
