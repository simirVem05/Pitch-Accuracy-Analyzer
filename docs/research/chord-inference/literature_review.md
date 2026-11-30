# Literature review — chord estimation and hypothesis weighting

Scope: what published work says about the parts of our problem the experiments test. **Published findings are
stated as such; our own measurements are in the other reports.** Citations are from the original papers or the
datasets' official documentation. I did not re-verify every bibliographic detail against the publisher in this
session; where a detail is from memory rather than from a file inspected here, it is marked *(not re-verified)*.
Datasets inspected directly: CASD readme/JAMS, GuitarSet Zenodo record and JAMS, McGill Billboard index and
archives, POP909-CL README/MIDI.

## 1. Chroma and template matching

- **Pitch-class profiles.** Fujishima (1999), "Realtime chord recognition of musical sound: a system using Common Lisp
  Music", *ICMC* — 12-bin PCP + binary chord templates; the origin of our template matching.
- **Harmonic pitch-class profile (HPCP).** Gómez (2006), *Tonal description of music audio signals*, PhD thesis, UPF —
  harmonic weighting of templates (a tone also contributes energy at its upper partials), tuning estimation. Our
  `harm` candidate is a simple version of this idea.
- **CENS.** Müller, Kurth & Clausen (2005), "Audio matching via chroma-based statistical features", *ISMIR* — the
  quantised, smoothed, normalised chroma our production uses. Designed for *audio matching* (robust to dynamics and
  timbre), not specifically for chord recognition; Müller & Ewert (2011), "Chroma Toolbox", *ISMIR* *(not re-verified)*.
- **NNLS chroma / Chordino.** Mauch & Dixon (2010), "Approximate note transcription for the improved identification of
  difficult chords", *ISMIR* — a non-negative least-squares fit of note profiles to a log-frequency spectrum before
  folding to chroma; reported gains particularly on chords whose tones are masked by partials. The Billboard
  `bothchroma.csv` files are this feature (bass and treble). It is a Vamp plugin (GPL); there is no Python
  implementation in our environment, so NNLS could only be evaluated where precomputed.
- **Component study.** Cho & Bello (2014), "On the relative importance of individual components of chord recognition
  systems", *IEEE/ACM TASLP* 22(2) — pre-filtering, the observation model, and post-filtering/transition modelling
  were varied independently. Reported (summary): temporal smoothing (filtering or an HMM) matters a lot; a simple
  smoothing filter recovers much of an HMM's benefit; template vs. Gaussian observation models matter less than
  feature choice and smoothing. This is the closest published analogue of our ablation and its conclusions match
  ours on smoothing (see `temporal_and_global_context.md`).

## 2. Sequence models, context, and bass

- **HMMs.** Sheh & Ellis (2003), "Chord segmentation and recognition using EM-trained hidden Markov models", *ISMIR*;
  Bello & Pickens (2005), "A robust mid-level representation for harmonic content in music signals", *ISMIR* — HMMs with
  musically informed transitions; Papadopoulos & Peeters (2007), "Large-scale study of chord estimation algorithms based
  on chroma representation and HMM", *CBMI* *(not re-verified)*.
- **Key-dependent models.** Lee & Slaney (2008), "Acoustic chord transcription and key extraction from audio using
  key-dependent HMMs trained on synthesized audio", *IEEE TASLP* 16(2) — joint key/chord modelling; also an early use
  of synthesised audio for training, which is what our POP909 condition does.
- **Musical context with bass.** Mauch & Dixon (2010), "Simultaneous estimation of chords and musical context from
  audio", *IEEE TASLP* 18(6) — a dynamic Bayesian network over key, chord, bass note and metric position; bass and
  metric position were reported to help, and the bass chroma in Chordino exists for this model.
- **Key profiles.** Krumhansl & Kessler (1982), *Psychological Review* 89(4) — the probe-tone profiles our tonic
  estimate uses; Temperley (1999), *Music Perception* 17(1) *(not re-verified)*.
- **Pop harmony statistics.** de Clercq & Temperley (2011), "A corpus analysis of rock harmony", *Popular Music* 30(1) —
  root-motion and chord-frequency statistics in rock, consistent with what our Billboard statistics show (IV and V
  root motion dominant, frequent ♭VII).

## 3. Learned chord recognition

- Reviews: McVicar, Santos-Rodriguez, Ni & De Bie (2014), "Automatic chord estimation from audio: a review of the
  state of the art", *IEEE/ACM TASLP* 22(2); Pauwels, O'Hanlon, Gómez & Sandler (2019), "20 years of automatic chord
  recognition from audio", *ISMIR*.
- Feature learning: Korzeniowski & Widmer (2016), "Feature learning for chord recognition: the deep chroma extractor",
  *ISMIR*; "A fully convolutional deep auditory model for musical chord recognition", *MLSP* 2016.
- Large vocabularies: McFee & Bello (2017), "Structured training for large-vocabulary chord recognition", *ISMIR*
  (`crema`); Jiang, Chen, Li & Xia (2019), "Large-vocabulary chord transcription via chord structure decomposition",
  *ISMIR*; Park et al. (2019), "A bi-directional transformer for musical chord recognition", *ISMIR* *(not re-verified)*.
- Ceiling arguments: Humphrey & Bello (2015), "Four timely insights on automatic chord estimation", *ISMIR* — reported
  that a large share of residual "errors" of strong systems are disagreements a human expert could also defend,
  i.e. the reference is a ceiling, not ground truth. CASD lets us measure this directly for our compatibility metric.

**Pretrained models considered (documented properties only; none installed or evaluated here):**

| model | vocabulary | input | licence (as documented) | fit for us |
|---|---|---|---|---|
| madmom CNN/CRF chord recognizer (Böck et al. 2016, *ACM MM*; Korzeniowski & Widmer 2016) | major/minor + N | full-mix audio | code BSD, model files non-commercial (CC BY-NC-SA) *(not re-verified)* | vocabulary too small (no 7ths, sus, power); full-mix trained |
| crema (McFee & Bello 2017) | 170 classes (roots × 14 qualities + N, X) | full-mix audio | ISC *(not re-verified)* | rich vocabulary, outputs probabilities; trained on full mixes, not Demucs `other`; TensorFlow/Keras dependency |
| BTC (Park et al. 2019) | maj/min or 170 | full-mix | research code *(not re-verified)* | same domain issue; heavier |
| Chordino (Mauch 2010) | template + HMM | full-mix | GPL Vamp plugin | interpretable; needs the Vamp host; not Python |

All are trained on full mixes, while we analyse separated accompaniment, and all produce labels or posteriors over
their own vocabularies, which would need mapping onto our 11 frozen qualities. We did not install any: the
protocol forbids new heavy dependencies without evidence of need, and the evidence below shows that most of our
measurable error is fixable without a learned front end.

## 4. Ambiguity, subjectivity, multiple annotators

- Ni, McVicar, Santos-Rodriguez & De Bie (2013), "Understanding effects of subjectivity in measuring chord estimation
  accuracy", *IEEE TASLP* 21(12) — multiple annotations of the same songs disagree enough that measured system
  accuracy depends on which annotation is the reference.
- Koops, de Haas, Burgoyne, Bransen, Kent-Muller & Volk (2019), "Annotator subjectivity in harmony annotations of
  popular music", *JNMR* 48(3) — the CASD paper: four experts per song; disagreement in level of detail and in pitch
  classes per chord. Koops et al. (2020), "Automatic chord label personalization through deep learning of shared
  harmonic interval profiles", *Neural Computing and Applications* *(not re-verified)* — models annotator-specific
  detail.
- Evaluation conventions: Harte, Sandler, Abdallah & Gómez (2005), "Symbolic representation of musical chords: a
  proposed syntax for text annotations", *ISMIR*; Pauwels & Peeters (2013), "Evaluating automatically estimated chord
  sequences", *ICASSP*; Raffel et al. (2014), "mir_eval", *ISMIR* (root / majmin / sevenths / tetrads comparisons).

## 5. Calibration and weighting

- Temperature scaling and calibration measures: Guo, Pleiss, Sun & Weinberger (2017), "On calibration of modern neural
  networks", *ICML* — a single temperature fit by NLL on held-out data; ECE. Brier (1950), *Monthly Weather Review* —
  the Brier score. These define what "calibrated probability" means for our weights: NLL-optimal temperature, ECE.
- The distinction that matters for us (our analysis, not from these papers): calibrated probabilities minimise
  expected *squared* error of a probability-weighted quantity; the *median* (mode, for crisp outcomes) minimises
  absolute error. Our harmonic-fit score is a probability-weighted expectation, so the choice of weighting and the
  choice of error metric are coupled.

## 6. Datasets used

- CASD: Koops et al. (2019); github.com/chordify/CASD; CC BY-NC-SA 4.0.
- McGill Billboard: Burgoyne, Wild & Fujinaga (2011), "An expert ground truth set for audio chord recognition and
  music analysis", *ISMIR*; Chordino features distributed with the dataset (ddmal.music.mcgill.ca).
- GuitarSet: Xi, Bittner, Pauwels, Ye & Bello (2018), "GuitarSet: a dataset for guitar transcription", *ISMIR*;
  zenodo.org/record/3371780; CC BY 4.0.
- POP909: Wang et al. (2020), "POP909: a pop-song dataset for music arrangement generation", *ISMIR*; POP909-CL /
  BACHI: arXiv:2510.06528 (per the dataset README).

## 7. Source separation and MIR

- Demucs: Défossez (2021), "Hybrid spectrogram and waveform source separation", *ISMIR MDX workshop*; Rouard, Massa &
  Défossez (2023), "Hybrid transformers for music source separation", *ICASSP* (htdemucs, the model we run).
- Separation as a front end for harmony: published work mostly uses harmonic–percussive separation
  (Ueda et al. 2010, *ICASSP*, HMM chord detection with refined features *(not re-verified)*); evidence on running
  chord recognition on a *Demucs `other` stem specifically* is thin. Our vocal-independence experiment measures the
  part that matters for us (vocal leakage into `other`).
