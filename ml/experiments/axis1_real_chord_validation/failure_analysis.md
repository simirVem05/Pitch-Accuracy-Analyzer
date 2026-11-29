# Failure analysis — what the recogniser does on real recordings

The full example tables, with top-5 hypotheses, evidence values and segment chroma, are in `failure_examples.md`. This file explains a selection.

**About the reference.** It is the Hooktheory crowd label, which is not verified. Where the evidence suggests the label simplifies the recording, that is said, but it **cannot be settled without listening** (`ANNOTATING.md`). "Chroma" means the beat segment's mean `other`-stem CENS; the top values are listed as pitch class:value.

## 1. Clear chords identified correctly

**`bruno_mars_when_i_was_your_man_audio` 52.83–53.68 s, label F:maj7, predicted Fmaj7.**
- Chroma A .57, F .54, E .43, C .40, so all four chord tones are present and nothing else is.
- Excess fit 0.23–0.25; the margin to the next chord (F) is 0.07–0.13.
- The 7th is in the instrumental, so the template with it wins.

**`kacey_musgraves_rainbow_official_audio` 33.20–33.65 s, label G:7, predicted G7.**
- Chroma F .66, G .54, D .38, B .36.
- The dominant 7th is the loudest pitch class, so G7 beats G with a margin of 0.22.

This is what the recogniser does well. When the `other` stem contains every tone of the chord and little else, exact accuracy is high: 68% of beats with excess fit 0.15–0.20 are exactly right.

## 2. Clear chords "missed": usually the third is absent from the stem

**`demi_lovato_stone_cold_audio_only` 2.11–2.53 s and 18.00–18.41 s, label F:min, predicted F5, posterior ≥ 0.975.**
- Chroma F .77–.81, C .54–.60, A♭ only .18–.21.
- The accompaniment at that point is essentially an open fifth. The minor third is faint in the stem, and the singer or another source probably carries it.
- The power-chord template explains the stem better than F minor does.

**`bruno_mars…` 30.19–30.56 s, label D:min, predicted D5.** The same pattern: F is at 0.25 against D .66 and A .69.

**Scale of the problem.** This "third missing" pattern is the **largest single error class: 20% of all labelled time** (post hoc split). Labelled minor triads come out as power chords 37% of the time, and major triads 23%.

**Harmonic consequence.** A power chord leaves both thirds at tier T2 (0.67). A sung minor third therefore scores 0.67 rather than 1.0: one tier low, but not a clash. The error under-credits correct thirds; it does not penalise wrong notes.

**Why this cannot be "fixed" by reading the vocal.** Using the vocal stem to supply the third would put the sung note into its own reference, which is the circularity CLAUDE.md warns against.

## 3. A real seventh, or a crowd simplification?

**`tame_impala_let_it_happen_official_audio` 86.61–87.10 s, label B, predicted Bmaj7.**
- Chroma D# .55, A# .53, F# .47, B .37.
- A# (the major 7th of B) is the **second-strongest** pitch class. Bmaj7 is a defensible reading of the stem, and "B" may be a simplification by the annotator.

**`gotye_somebody_that_i_used_to_know_2015_remaster` 101.52–102.01 s, label C, predicted Csus2/Gsus4 with posterior 1.00 and margin 0.25.**
- Chroma C .55, D .50, G .30, while E (the third of C) is not in the top five.
- The instrument plays a C–D–G sonority, i.e. Csus2 or C(add9) without the third. It is treated as an "error" only because the label says C.

These cases are counted as wrong in every table. If listening confirms the recording, the true accuracy is higher than reported. Seventh added (8.7%) and the sus/power classes are where this would move the numbers.

## 4. Ambiguous voicings: the right chord is in the top 3, and the evidence says so

**`christina_aguilera_hurt_audio` 83.36–83.75 s, label C, predicted Cmaj7, `LOW_EVIDENCE`, margin 0.0015.**
- Chroma E .64, C .60, B .28.
- C, Cmaj7 and Em share E and the strong C. The extra B tips the choice to Cmaj7 by 0.0015.
- Evidence is low, and the status is correctly `LOW_EVIDENCE`.

**`christina_aguilera_hurt_audio` 74.68–75.07 s, label E:min, predicted E5.**
- Chroma B .67, E .45, G .34, so the third is moderate. Em is second, 0.0015 behind.

**`kacey_musgraves…` 35.04–35.55 s, label C:min7, predicted B♭sus2.**
- Chroma B♭ .69, C .43, G .30, F .26, with no E♭.
- Cm7 without its third has the same core as B♭sus2 (B♭, C, F), so the label is the third-ranked chord.

**Top-k recall reflects this.** Top-3 recall is 64% and top-5 76%, against 34% exact. The compatibility score uses a weighted *distribution* of chords, not just the top one, so ambiguity of this kind costs less than the exact-chord figure suggests.

## 5. The repetition prior fixes an error

All three cases are ties broken toward the chord the song keeps playing.

**`mariah_carey_all_i_want_for_christmas_is_you` 76.97–77.76 s, label C.**
- A says Cmaj7 (B .31 present; margin 0.0044). B says **C**.
- C recurs in the song's confident beats with similar context. The 0.0044 tie is broken toward the chord the song keeps playing, and here that is the annotated one.

**`miley_cyrus_party_in_the_u_s_a_audio` 35.76–36.36 s, label E♭:min.** A says D#5, B says **D#m**. The weak F# (.32) is the minor third, and D#m is the song's recurring chord.

**`kacey_musgraves…` 29.95–30.44 s, label B♭.** A says A#5, B says **A#**, with D at .32 as the third.

## 6. The repetition prior introduces an error

These are the frequency-bias failure that experiment 4 predicted.

**`mariah_carey…` 96.94–97.73 s, label G, A correctly says G, B says Em7.**
- Em7 (E G B D) contains all of G major plus E, and E is present at .26.
- Em7-like contexts are common in the song's confident beats, and the local margin was only 0.016. The prior picked the song's more frequent near-tie.

**`tame_impala…` 41.47–41.96 s and 46.28–46.76 s, label F#:min, A says F#m, B says F#m7.** The same pattern: E is present at .27–.29, and F#m7 occurs elsewhere.

**Overall.** 26 fixes against 11 harms, and 33 changes where both methods are wrong. Almost all action is in `LOW_EVIDENCE` beats (18 fixes, 5 harms), where A is right only 16% of the time anyway.

## 7. Confident and wrong

**`i_have_nothing` 78.72–79.11 s, label A:min7, predicted Dsus2/Asus4 with posterior 1.00 and excess fit 0.128 (`CHORD`).**
- Chroma D .56, E .54, A .41, C .28.
- The D is not in Am7. It could be a suspended or passing tone in the arrangement, or the next chord arriving early.
- A 2.6 s sung A spans this beat. Its compatibility is 1.0 under both readings, because A is a chord tone of both: an example of "chord wrong, score right".

**`tame_impala…` 76.05–77.02 s, label F#, predicted F#sus2 with posterior 1.00.**
- Chroma F# .67, G# .59, C# .38, with A# not in the top five.
- The stem plays the sus2/add9 sonority without the third (compare §3).

**Overconfidence in numbers:**
- 60% of labelled time has posterior ≥ 0.9, yet only 41% of that time is correct.
- **55% of all errors are made with posterior ≥ 0.9.**
- The posterior is a relative weight among templates; it is not a probability of being right.
- Excess fit is the better signal: AUROC 0.79 against 0.61.

## 8. Low confidence but correct

**`paramore_the_only_exception_audio` 30.02–30.49 s, label E:maj7, predicted Emaj7, `LOW_EVIDENCE` with excess fit −0.195.**
- Chroma E .52, D# .44, F .37, F# .35, G# .33. That is nearly flat, and F (not in Emaj7) is third.
- The best template happens to be right. Low evidence correctly says this should not be trusted.

**`gotye…` 22.69–23.15 s, label D:min, predicted Dm, `LOW_EVIDENCE`.** Similar: a nearly flat chroma, and the right answer by a small margin.

## 9. Chord changes within long sung notes

**`bruno_mars…` 46.20–48.90 s, sung F (2.7 s) across two annotated chords, mostly B♭.**
- F is the fifth of B♭ and fits the other chord as well.
- H_ref = H_A = 0.963. Per-beat aggregation handles the change, and both readings agree.

**`gotye…` 22.42–24.64 s, sung D (2.2 s) across two annotated chords, mostly C.**
- A predicted C5 for the dominant part. D is the 9th over C (T2), so H_A = 0.866 and H_ref = 0.857, nearly identical despite the wrong chord.

## 10. When misidentification changes a note's score substantially

**`ariana_grande_into_you_official_video` 25.12–25.30 s, sung A, label F#:min (A is the minor third, T1).**
- A predicts G#maj7 (G# C D# G), over which A is a semitone clash (T4). H_ref = 1.00 against H_A = 0.01.
- The whole song is anomalous: 0% exact, 16% top-3, although root accuracy is 75%.
- Its chroma repeatedly shows G#, A# and F next to A (e.g. 10.63 s), which does not fit the F#-minor tab. Tuning is +4 ¢, so that is not the cause. Either the synth parts contain pitch content the tab ignores, or the tab chords do not describe this production.
- This is the single most important song to check by ear.

**`mariah_carey…` 88.44–88.54 s, sung E for 0.10 s, label A:hdim7.**
- A:hdim7 = A C E♭ G, the same pitch set as Cm6. Over it, an E natural is a clash (T4, H_ref = 0).
- A predicts Em, so H_A = 1.0.
- A 0.1 s E against a chromatic minor-sixth chord is plausibly a scoop or passing tone. The singer is not assumed to fit every note. Here the *reference* says "clash" and the *prediction* says "chord tone", so the prediction is too lenient.

**Overall.** About **11% of note time moves by at least one tier** (|ΔH| ≥ 1/3), and only 1.5% by two or more tiers. In **36% of note time the predicted chord is wrong but the sung note's score is within 0.1 of the reference.** Wrong chords usually share the sung pitch class's role: a power chord for a triad when the root or fifth is sung, Csus2 for C when C or G is sung.
