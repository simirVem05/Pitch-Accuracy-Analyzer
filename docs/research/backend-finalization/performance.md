# Performance

Script: `ml/experiments/backend_finalization/profile_stages.py` → `results/performance.json`.

Setup:
- Paradise (Sade), 217.8 s of audio;
- Apple silicon (arm64), PyTorch MPS for Demucs, an idle machine;
- every stage is the production function.

Peak RSS is process-wide (`ru_maxrss`), so it only grows; the increase across a stage bounds that stage's peak.

| stage | seconds | s per audio minute | peak RSS after stage |
|---|---|---|---|
| load Axis 2 model (hash-verified) | 0.25 | — | 347 MB |
| load Axis 1 transitions (hash-verified) | 0.0004 | — | 347 MB |
| header probe | 0.007 | — | 351 MB |
| **Demucs separation** | **18.2** | 5.0 | 2,271 MB |
| stem checks | 0.005 | — | |
| resample `other` | 0.32 | 0.09 | 2,379 MB |
| tuning estimate | 0.16 | 0.04 | |
| tuning-corrected CENS | 0.23 | 0.06 | |
| accompaniment guard (band level + excess-fit chord share) | 0.14 | 0.04 | |
| beat tracking (drums) | 0.48 | 0.13 | |
| harmonic context, whole stage | 0.75 | 0.21 | 2,633 MB |
| **CREPE on the vocal stem** (full, 20 ms, Viterbi) | **60.0** | 16.5 | 3,065 MB |
| note segmentation | 0.015 | — | |
| local reference mask | 0.0006 | — | |
| **pYIN on the bass stem** | **26.0** | **7.2** | **4,142 MB** |
| bass aggregation | 0.003 | — | |
| chord inference: emissions + forward–backward over 132 states, 362 beats | 0.005 | — | |
| Axis 1, whole stage | 0.017 | — | |
| Axis 2 features | 0.10 | — | |
| Axis 2, whole stage | 0.13 | — | |
| **pipeline total** (probe → Axis 2) | **105.2** | 29.0 | 4.1 GB |

The full `analyze_real_audio.py` run took 156 s. It was measured while other validation jobs ran, so it is not
representative; the stage timings above are.

Findings:
- **CREPE (57%), pYIN (25%) and Demucs (17%) are about 99% of the time.** Chord inference and both axes' scoring
  take 0.15 s together.
- **pYIN costs 7.2 s of CPU per audio minute.** That is within the research cost criterion (≤ ~10 s/min) and
  matches the research measurement (6.9 s/min in the parity run). It is skipped entirely when the accompaniment is
  untrusted.
- **pYIN raises peak memory by about 1.1 GB on a 3.6-minute song.** librosa's pYIN frames the whole signal
  (4096-sample frames at a 220 hop) at once. A longer song scales this linearly: about 6 GB for a 20-minute
  upload, the processing limit.
  - Chunked pYIN would bound memory, but its pitch HMM is global, so chunking would change outputs relative to the
    validated implementation. It was not done.
  - If memory becomes a constraint, chunking with overlap should be validated against the parity fixtures first.
- **Each heavy stage runs once per upload:** Demucs, CREPE and pYIN once; chord inference once per beat segment,
  not per note.
- **The frozen artifacts load once per process** (`lru_cache` for the transitions, the module cache for the model)
  and before separation.
- **No research dataset is read at runtime.** `axis1_transitions.json` (14 KB, tracked) and the three Axis 2 files
  are the only artifacts.
