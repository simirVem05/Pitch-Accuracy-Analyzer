# Failure analysis — where the compatibility rules go wrong, with examples

Chords are **given**: either scenario chords or experiment 5's Hooktheory labels (unverified crowd labels; CC BY-NC-SA 3.0, attribution: Hooktheory TheoryTab contributors). Recognition errors play no part here.

Full tables:
- `compatibility_table_audit.md`
- `variant_comparison.md`
- `melodic_context.md`
- `real_song_diagnostics.md`

## 1. The table treats the tritone above the root as a no-licence clash (fixed in B)

Over maj, sus2, sus4 and power chords, the ♭5/♯11 was T4, the same class as a ♭9 over a major tonic. Two traditions contradict that:
- **Blues and rock:** the ♭5 over a major or power chord is the *blue fifth*, one of the defining blue notes. The table already gives it T3 over minor and min7 chords, so A was inconsistent with itself.
- **Lydian practice:** over a major triad functioning as IV, ♯11 is a *diatonic* scale tone (in C major, B over F). A already gives it T2 over maj7.

Every CST reading of these chords puts the note at T3 or better. B moves it to T3.

Real passages:
- **`paramore_the_only_exception_audio` 244.12–245.06 s:** D# over A, tab key B mixolydian.
  - In B mixolydian, the A chord is ♭VII, and its scale from A is A lydian. So D# is a diatonic ♯11 here, not a clash.
  - A scores 0, B scores 1/3. A key-aware reading would give 2/3.
- **`tame_impala_let_it_happen_official_audio` 34.00 s:** D# over A in an A-lydian tab, sung as a passing tone. The same diatonic ♯11.

## 2. Function-dependent tones that no static table can get right

The same interval over the same chord quality is idiomatic in one functional position and foreign in another. A context-free table must pick one tier, so it fails the other case.

| scenario | expected | A / B | D_key |
|---|---|---|---|
| F over G as V in C (the implied 7th of V7) | T2 | T3 | T2 |
| F# over G as V in C (non-diatonic, contradicts dominant function) | T3–T4 | **T2** | T4 |
| F over Em as iii in C (the key's 4th: diatonic avoid tone) | T3 | **T4** | T3 |
| B over Dm as ii in C (dorian 6) | T2 | T3 | T2 |
| F over E as V in A minor (♭9, Andalusian) | T3 | **T4** | T3 |
| C over B° as vii° in C (♭9 = tonic) | T3 | **T4** | T3 |

Real passages:
- **`bruno_mars_when_i_was_your_man_audio` 68.44–69.18 s:** sung F over G in C major for 0.74 s. This is exactly the first row: the implied V7.
  - A and B give 1/3.
  - The old STEP_RESOLUTION rule lifted it to 2/3, but for the wrong reason: "followed by a step". It would lift a genuinely wrong note the same way.
- **`christina_aguilera_hurt_audio` 36.18–36.58 s:** F# over Am in an E-minor tab. Am is iv in E minor, so the scale from A is dorian and F# is diatonic. A and B give 1/3; a key-aware reading gives 2/3.

**D_key** (the chord's diatonic reading under a *known* key) passes 47 of 48 definitive scenarios. But it is harsh on chromatic colour, because every tone outside the key becomes T4:
- it fails the minor-major 7th over a tonic minor
- it marks locrian ♮2 over half-diminished as a clash

It also needs a reliable key, and experiments 4–5 showed the automatic key estimate is not reliable (about 60% on synthetic data). **D_key is a direction, not a candidate for integration yet.**

## 3. Ambiguity the point value hides

- **Major/minor conflict.** A 50/50 C vs Cm hypothesis scores a sung E at 0.5. Its identity spread is 1.0: it is a chord tone under one reading and a clash under the other. "0.5" describes neither. C reports the spread separately.
- **Power chords.** Over C5, E and E♭ both score 2/3. That is the *most generous* reading (major or minor completion), and C's band is [0, 2/3] for E and [1/3, 2/3] for E♭.
  - The policy is defensible: no sounding tone contradicts either third.
  - But a sung major third in a minor-key song is not detectable from the chord alone.
- **Merged sets.**
  - B♭ over the {C, D, G} set = C7sus2 (T2) or Gsus4 with a minor third against the 4th (T3), so it averages to 0.5.
  - E♭ over the same set is the ♭3 of Csus2 (T3) or the ♭13 of Gsus4 (T4), so it averages to 0.17. Csus2 + E♭ is the very common m(add9) sonority, which suggests the average is slightly harsh.
  - B's ♭5 change also leaks C# = 0.17 into this set, because C# is the ♭5 of Gsus4.
  - These are small, but they are real artefacts of averaging two readings with no evidence for either.

## 4. Context rules that forgive by geometry, not by music

**STEP_RESOLUTION (experiment 2) fires whenever the next note is a step away and supported.** Most melody notes move by step, so it forgives:
- 16% of all textbook-unexplained dissonances in the synthetic phrases
- **24% of sustained (≥ 1 beat) unexplained dissonances**

On real excerpts it lifts counterfactual pitch classes almost as often as sung notes (ratio 2.0).

Example: `ariana_grande_into_you_official_video` 52.78–53.72 s, G# over D, 0.94 s. A sustained ♯11 under the tab's chord was lifted only because the next note is a step away. (Experiment 5 found this song's labels doubtful in any case.)

**ANTICIPATION (experiment 2) needs only that the *harmony after* the note supports its pitch class.** It never checks that the singer actually moves into that chord on the same pitch.
- Synthetic precision is 0.29.
- Example: `gotye_somebody_that_i_used_to_know_2015_remaster` 94.40–94.90 s, F over C (the avoid 11), 0.5 s. Lifted because the harmony in the following 0.5 s supports F, though the melody does not continue on F.
- The revised rule, requiring the same next pitch, has precision 0.98 and 0 false positives.

**SUSPENSION (experiment 2) checks the *harmony before*, not the sung preparation.**
- Example: `kacey_musgraves_rainbow_official_audio` 32.46–33.32 s, D# over G7 (♭13), 0.86 s. Lifted as a "suspension" because the harmony in the preceding 0.5 s supported D#, but the singer did not hold D# over the change.
- Revised (sung preparation): precision 0.93.

**CROSSES_CHANGE awards the better half of a note that spans a chord change.**
- On real excerpts it lifts counterfactual pitch classes *more* often than sung notes (ratio 0.38). A random pitch class is more likely to fit one of two chords than a sung note is to need rescuing.
- Experiment 3's per-beat, duration-weighted aggregation already scores such notes as the time-weighted mix, which is the defensible answer. Drop the rule.

## 5. Rules that are right but too narrow

**PASSING and NEIGHBOR are the only specific rules.** On real excerpts sung notes are lifted 12.8× and 3.2× more often than alternatives.

**Their strict-textbook precision (0.72 / 0.84) is low only because they accept a stable extension (T2) as a supporting neighbour.** Post hoc, 218 / 218 and 153 / 153 of their textbook-"unexplained" firings are valid once that is allowed. Whether a passing tone between a 9th and a 3rd should count is a style question, and the rules' choice suits pop/R&B.

**The real defect is the absolute 0.35 s duration limit.** Every textbook passing or neighbour tone they missed in the synthetic phrases was longer than 0.35 s: eighth notes below about 86 BPM.
- Example: `mariah_carey_all_i_want_for_christmas_is_you` 160.72–161.62 s. A textbook neighbour tone (A over Cm, the dorian 6, 0.9 s) gets no lift from the revised rules. Only the over-forgiving STEP_RESOLUTION caught it.

A beat-relative limit (≤ ½ beat) is the obvious fix. It is a parameter change, so it needs listener confirmation, and it is not applied here.

## 6. Sustained low-tier sung notes on real songs

On the 63 songs with predicted chords, 1.7% of notes are ≥ 0.4 s and score ≤ 1/3. Examples (predicted chords, so recognition error is mixed in):
- `luther_vandross_here_and_now` 31.70 s: G# over a maj7, 0.40 s, H = 0
- `giveon_heartbreak_anniversary_audio` 49.74 s: C over a maj7, 0.42 s, H = 0.06

These are the most valuable notes for a listening study: they are the cases where a *wrong* note and an *expressive* note would be indistinguishable to the rules. Neither the singer nor the rules is assumed right; the list in `real_song_diagnostics.md` is where human judgements would settle it.
