# Literature review — bass in chord recognition and bass-line extraction

Scope: what published work says about (1) using bass evidence for chord recognition, (2) extracting a bass line from
audio, (3) temporal models. Written from memory of the literature; no paper was re-read for this investigation, so
specific numbers are omitted and claims are marked **[unverified detail]** where a figure or design choice is quoted
from memory. Nothing here was used as a target; every claim relevant to a decision is re-measured in this project.

## 1. Bass in chord recognition

- **Mauch & Dixon (2010), "Simultaneous estimation of chords and musical context from audio"** (IEEE TASLP). A
  dynamic Bayesian network with key, metric position, chord and *bass* nodes, observing separate NNLS-style treble
  and bass chroma. The bass node lets the model represent inversions and passing bass notes, and the paper reports
  that the bass layer improves recognition, most visibly on chord segmentation/root. **[unverified detail: the size of
  the gain and which metric it was largest on]**. Relevance: the closest published design to "bass as a separate
  observation of the chord, not as part of the chroma"; it models the bass as *a* chord tone with a learned/
  hand-set preference for the root, which is the shape tested here as the "inversion-aware" and "empirical" tables.
- **Mauch (2010), PhD thesis; Mauch & Dixon (2010), "Approximate note transcription for the improved identification
  of difficult chords"** (ISMIR). NNLS chroma, the source of Billboard's bass/treble Chordino features used here.
  Bass and treble chroma are computed from different spectral ranges with different weighting profiles.
- **Ni, McVicar, Santos-Rodriguez & De Bie (2012), "An end-to-end machine learning system for harmonic analysis of
  music"** (HPA; IEEE TASLP). Extends the DBN idea with bass-chroma observations and inversions in the vocabulary;
  reports that bass helps the "MIREX bass" (root-and-bass) metric. **[unverified detail]**
- **Harte (2010) / MIREX evaluation**: the root-and-bass and inversion-aware evaluation vocabularies exist because
  inversions are annotated in Isophonics/Billboard but are a minority of chord time; this matches the 7.5% inversion
  share measured on Billboard here.
- **Deep models (McFee & Bello 2017 "Structured training for large-vocabulary chord recognition"; Humphrey & Bello
  2012; Korzeniowski & Widmer 2016)** learn from full-spectrum inputs and include the bass implicitly; McFee & Bello
  predict root, bass and pitch classes as structured outputs. **[unverified detail: whether the bass head improved the
  chord metric]**. Not directly applicable: this project has no in-domain training labels.

Takeaway used here: the established design treats bass as a **separate observation conditioned on the chord** with a
root preference and non-zero probability on other chord tones and on non-chord tones (passing). That is the
`P(bass interval | quality)` likelihood with a reliability mixture tested in `chord_scoring_experiments.md`.

## 2. Bass-line extraction

- **Goto (2004), PreFEst** ("A real-time music-scene-description system: predominant-F0 estimation for detecting
  melody and bass lines in real-world audio signals", Speech Communication). Models the low band as a weighted
  mixture of harmonic tone models and tracks the predominant low F0 with multiple agents. The origin of "bass line
  from a mixture" as a separate task. **[unverified detail: band limits]**
- **Ryynänen & Klapuri (2008), "Automatic transcription of melody, bass line, and chords in polyphonic music"**
  (Computer Music Journal). Note-level HMM bass transcription from a multiple-F0 salience, with a musicological
  (key-dependent) note-transition model; also chords. **[unverified detail: reported bass accuracy]**
- **Salamon & Gómez (2012), Melodia**; **Bittner et al. (2017), deep salience representations** — predominant-pitch
  methods for melody; the salience approach also applies to bass. **Abeßer et al.** (e.g. 2017, "Deep learning for
  jazz walking bass transcription", AES Semantic Audio) — walking bass in jazz is a known hard case (every beat a new
  note, many non-root tones). **[unverified detail]**
- **de Cheveigné & Kawahara (2002), YIN**; **Mauch & Dixon (2014), pYIN** — monophonic f0 with a difference function;
  pYIN adds an HMM over pitch candidates and a voicing probability. Monophonic, which suits a separated bass stem.
- **Kim, Salamon, Li & Bello (2018), CREPE** — CNN monophonic pitch on 1024-sample 16 kHz frames; trained on
  synthesized and real data with a 32.7 Hz–1975.5 Hz output range (C1–B6) **[unverified detail]**, so low bass notes
  (E1 = 41.2 Hz) are inside its range but the 64 ms window holds only ~2.6 periods at E1.
- **Hermes (1988), subharmonic summation**; **Klapuri (2006), "Multiple fundamental frequency estimation by summing
  harmonic amplitudes"** (ISMIR) — harmonic summation salience, the basis of the `hsum` candidate.
- **Bittner et al. (2022), basic-pitch** — lightweight polyphonic note transcription; not tested (new dependency,
  and the protocol's cost/dependency criterion favours what is already installed).

## 3. Source separation and bass

- **Défossez et al. (2019/2021), Demucs; Rouard, Massa & Défossez (2023), Hybrid Transformer Demucs (htdemucs)** — the
  production separator. The bass stem is trained on MUSDB18-HQ (plus extra data for some releases)
  **[unverified detail]**, i.e. mostly electric bass in pop/rock. Nothing in the literature reviewed characterizes
  bass-stem pitch accuracy for upright or synth bass; this investigation measures it (`bass_ground_truth_validation.md`).

## 4. Temporal models

- **Sheh & Ellis (2003)** — HMM chord recognition from chroma. **Bello & Pickens (2005)** — musically-informed
  transition matrices (circle-of-fifths distances). **Cho & Bello (2014), "On the relative importance of individual
  components of chord recognition systems"** (IEEE TASLP) — reports that the self-transition probability (smoothing)
  matters much more than the off-diagonal structure of the transition matrix. **[unverified detail]** This matches
  the previous investigation (uniform vs learned switches gave a smaller gain than p_stay) and is re-checked here.
- Mauch & Dixon's DBN conditions chord changes on metric position; here the analogous cheap mechanism is
  "bass-informed transitions" (self-transition lowered where the bass changes).
- **Forward–backward marginals vs Viterbi**: marginals give a per-beat distribution, which is what
  H = Σ w·compat needs; Viterbi gives one path and no weights.

## 5. What the literature does not settle for this project

1. Whether bass helps *compatibility* (expected-tier vectors) as opposed to chord labels; no work found evaluates it.
2. How a Demucs bass stem behaves as the bass observation (all bass-aware systems above use mixture-domain bass
   chroma or a dedicated transcription).
3. The interaction of bass with an HMM: in the DBN work both are present; separate contributions are not isolated in
   the form needed here (configuration F vs D).
