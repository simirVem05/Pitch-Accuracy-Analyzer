# Manual chord annotation and verification

The labels used so far are **Hooktheory crowd-sourced transcriptions**. They are independent of our code, but nobody here has checked them against the recordings. This file explains how to turn them into **verified** labels, and how to add passages that no source covers.

## 1. What you need

- **The exact recording** each feature file was built from.
  - Check `data/main_data/<song_id>/metadata.json` → `source_sha256`. Then, for your file, run `shasum -a 256 "<file>.mp3"`. The hashes must match.
  - A different master, edit or upload is a different recording, even when the song is the same. Times would not line up.
- **Legitimate audio only**: your own purchases, or downloads a service's terms allow. Do not use unauthorized rips.
- Put the files in `data/song_mp3s/`. It is Git-ignored. The audio never needs to leave your machine, and nothing here uploads it.
- **A player that shows time to 0.01 s with a label track**, such as [Sonic Visualiser](https://sonicvisualiser.org) (free) or Audacity.

## 2. The CSV format (`annotation_template.csv`)

One row per chord span, times in seconds **of that exact file**:

| column | meaning |
|---|---|
| `song_id` | folder name under `data/main_data/` |
| `start_s`, `end_s` | chord span; spans in one `segment_id` must not overlap |
| `chord_label` | Harte syntax (see below); `N` = no chord, `X` = cannot tell |
| `uncertainty` | `sure` / `unsure` (`unsure` rows are excluded from primary metrics) / `unverified` (imported, nobody checked) |
| `source` | `manual`, or `hooktheory-verified` when you checked an imported row |
| `annotator` | your initials |
| `segment_id` | a passage name, e.g. `chorus2`; keep the Hooktheory tab id when verifying one |
| `key` | optional, e.g. `G:major`, `A:minor`, `D:dorian`; used for borrowed-chord analysis |
| `original_label` | for verified imports, the original row's label |
| `notes` | free text, e.g. "third only in the vocal", "bass pedal" |

**Chord syntax** (Harte, plus a few aliases):

| type | written as |
|---|---|
| triads | `C`, `C:min`, `C:dim`, `C:aug`, `C:sus2`, `C:sus4`, `C:5` (power chord) |
| sevenths | `C:7`, `C:maj7`, `C:min7`, `C:hdim7`, `C:dim7`, `C:minmaj7` |
| sixths and extensions | `C:6`, `C:min6`, `C:9`, `C:maj9`, `C:min9`, `C:add9`, `C:7sus4`, or explicit degrees `C:(3,5,9)` |
| inversions | `C/3`, `C/5`, `C:7/b7`. The bass is a **degree**, not a note name |

Sharps and flats are both fine (`F#`, `Gb`). Chroma cannot see octaves, so inversions are kept but do not change the pitch-class set.

## 3. What to label (this decides what is being measured)

1. **Label the accompaniment's harmony at that moment.** Write the chord a session musician would write over that bar for the band.
2. **When the band plays an open fifth or a sus voicing and the third comes only from the singer, write what the band plays** (`E:5`, `C:sus2`) and note "third in vocal". That is the case behind the largest error class (`summary.md`), and the note is what lets the analysis separate the two readings.
3. **Mark changes where they actually happen**, even off the beat, and include anticipations.
4. **Use `N` for genuinely chordless stretches** (drums only, a cappella) and `X` where you cannot tell. Do not guess; use `unsure`.

## 4. Job A — verify the existing Hooktheory passages (highest value)

The aligned rows are in `data/experiment_archives/axis1_real_chord_validation/hooktheory_aligned.csv`. For each song, copy its rows into your own CSV. Then:
- listen to each span
- correct the label and boundaries
- set `uncertainty` to `sure` or `unsure`
- set `source` to `hooktheory-verified`
- fill in `annotator`

Spans on our timeline:

| song_id | spans (s) | what to listen for |
|---|---|---|
| gotye_somebody_that_i_used_to_know_2015_remaster | 19.2–46.7, 48.3–61.5, 93.8–122.9 | is "C" really C+D+G (sus2/add9)? Is "Dm" an open fifth? |
| christina_aguilera_hurt_audio | 22.3–47.4, 73.6–94.0 | "E:min" predicted E5 for 16 s: is the third in the piano? |
| ariana_grande_into_you_official_video | 4.6–40.2, 40.1–57.9 | 0% exact: do the tab chords describe the synths at all? |
| billiejean_mj_full_song | 29.4–50.0 | tuning is +42 ¢ (near a quarter tone); "Ab:min7" vs G#5 |
| one_dance_drake_full_song | 11.7–29.1 | "Eb:min" predicted D#5 |
| justin_bieber_baby_ft_ludacris | 14.7–29.3 | Bb vs Gm |
| paramore_the_only_exception_audio | 22.4–41.1, 64.1–85.0, 244.0–262.6 | B vs B5; "Eb:hdim7" |
| mariah_carey_all_i_want_for_christmas_is_you | 57.4–83.0, 82.9–102.1, 143.7–172.5 | the chromatic turnaround (hdim7 / m6 / 7♭9 labels) |
| bruno_mars_when_i_was_your_man_audio | 13.8–39.7, 39.7–52.9, 52.8–77.5 | Dm vs D5 |
| tame_impala_let_it_happen_official_audio | 33.3–54.7, 62.6–91.9 | "B" with a strong A#: B or Bmaj7? |
| demi_lovato_stone_cold_audio_only | 0.4–30.2 | Fm vs F5 |
| i_have_nothing | 59.1–81.3 | Am7 with a strong D |
| kacey_musgraves_rainbow_official_audio | 15.6–37.5 | Cm7 vs B♭sus2 |
| miley_cyrus_party_in_the_u_s_a_audio | 11.8–41.2, 46.4–66.4 | |
| ne_yo_so_sick | 60.9–81.1 | |

**If you do only part of Job A:** the first six rows decide whether the dominant error classes (missing thirds, sus/add9 sonorities) are recogniser errors or simplifications in the crowd labels.

**Two people labelling the same span independently** gives inter-annotator agreement, which this experiment could not measure.

## 5. Job B — new passages that no source covers

These are the gaps in the current evidence, in priority order:

| # | song_id | passage | why |
|---|---|---|---|
| 1 | you_raise_me_up | the final choruses around and after the key change (a Hooktheory tab near 196–227 s was rejected because the repeated chorus made its offset ambiguous) | key changes are unmeasured |
| 2 | i_have_nothing | the last chorus, including the modulation | key changes are unmeasured |
| 3 | at_last | about 30 s of verse and the bridge | dense standard harmony, sevenths and extensions; no source |
| 4 | luther_vandross_here_and_now | one verse and chorus | R&B extensions; no source |
| 5 | norah_jones_don_t_know_why | 10–38 s and 60–82 s (tabs exist but were rejected for repeated sections) | jazz extensions |
| 6 | kelly_clarkson_because_of_you_audio | 127–160 s and 172–214 s (tabs rejected the same way) | dense ballad |
| 7 | any two songs | an intro or breakdown with drums only, or an a cappella bar | no-chord recognition is unmeasured |
| 8 | jeff_buckley_hallelujah | 60–110 s | sparse guitar voicings |

Aim for **20–30 s per passage**, which is about 15–25 minutes of careful listening.

Listener-verified labels for about **10 songs × 2 passages** would give roughly 900 beats. That matches the current crowd-labelled set and is enough to recalibrate γ on one half and test it on the other.

## 6. Validate and run

```bash
venv/bin/python -I ml/experiments/axis1_real_chord_validation/validate_annotations.py my_labels.csv
venv/bin/python -I ml/experiments/axis1_real_chord_validation/real_chord_validation.py --annotations my_labels.csv                  # with Hooktheory
venv/bin/python -I ml/experiments/axis1_real_chord_validation/real_chord_validation.py --annotations my_labels.csv --no-hooktheory  # verified only
venv/bin/python -I ml/experiments/axis1_real_chord_validation/report.py
```

When verified and Hooktheory rows overlap, the evaluation treats them as two annotators automatically:
- agreeing spans are kept
- disagreeing spans become `disputed` and are reported as inter-annotation agreement

**Verified labels used to recalibrate γ or the tiers are development data.** Keep a separate set of songs untouched for the final check.
