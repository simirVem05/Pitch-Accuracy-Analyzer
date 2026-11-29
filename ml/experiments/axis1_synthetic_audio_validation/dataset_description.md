# Dataset description — `data/synthetic_axis1_validation/`

**Contents:** 14 original recordings, 23–33 s each, totalling 349 s (311 MB) and 380 sung notes. Each case directory holds:

| file | content |
|---|---|
| `full_mix.wav` | vocals + other + bass + drums (exact float sum) |
| `vocals.wav`, `other.wav`, `bass.wav`, `drums.wav` | clean stems; a silent stem where the case has no such part |
| `ground_truth.json` | sample rate, duration, tempo, every beat and downbeat, drum span, tuning; every chord (start, end, root, quality, pitch classes, voicing, bass note); every note (start, end, MIDI, frequency, detune, vowel, vibrato, design labels) with its Table B relation and expected value |
| `runs/{clean,full}/` | recorded backend outputs (`run.json`, `context_and_pitch.npz`) |
| `demucs/` | the Demucs stems from the full run |

Format: 44.1 kHz mono, 32-bit float WAV, regenerated deterministically from the score (`spec_sha256` in each `ground_truth.json`). Everything sits under the Git-ignored `data/` directory.

## Synthesis

| part | how it is made | why |
|---|---|---|
| `other` | sustained detuned **pad** (8 sawtooth-like partials, two voices ±5 c, 150 ms attack), plus a struck **piano** (10 slightly inharmonic partials, per-partial exponential decay) re-struck on every beat. Close voicing in MIDI 55–66, plus the root in 48–59 | harmonic spectra and onsets, so CENS and Demucs see instrument-like material rather than pure sines |
| `bass` | plucked tone, 8 partials, root in MIDI 36–47 on beats 1 and 3 | gives Demucs a bass line to separate; production never reads it |
| `drums` | kick (pitch-swept sine), snare (tone + noise), closed hi-hat (differenced noise) on 8ths | for the beat tracker; case 07 has drums only in the middle |
| `vocals` | **formant voice v2**: coherent harmonic source with spectral tilt; 3 vowel formants (a/e/o/i/a/u cycled per note, raised 15%) plus a singer's-formant peak; onset scoop from −35 c over ≤ 60 ms; **5–6 Hz vibrato of ±55 c**, fading in after 180 ms on notes ≥ 0.45 s; 8 c slow jitter; shimmer; breath noise; a 60 ms band-passed fricative at each onset; 35 ms attack and 60 ms release; 60 ms articulation gap; rests between phrases; small-room reverb (0.6 s tail) | voice-like enough for Demucs to separate (see below); clearly pitched for CREPE |

**Levels:** vocal RMS 0.10 over sung time, `other` 0.07, bass 0.05, drums 0.06 over the drummed span. Each mix is scaled so its peak is ≤ 0.89. Case 10b scales the accompaniment by −30 dB; case 10a has none.

**How realistic the voice is.** It is a source-filter voice:
- no articulated lyrics (fricative onsets only)
- no glottal-pulse shape model
- static formants within a note

A listener would not mistake it for a singer.

**Voice v1 vs v2.** Voice v1 had formants only and ±22 c vibrato, and **Demucs did not separate it at all**: about 99% of it went to `other`. Voice v2 was arrived at with a separation-only probe on case 01, which found vibrato depth to be the decisive cue (±22 c: 0.3 dB vocal SDR, ±40 c: 5 dB, ±55 c: 11 dB). Over all 14 cases, voice v2 separates with a median vocal SDR of 9.8 dB. 30–46% of the vocal still remains in `other` in four cases.

The voice-v1 runs are archived in `data/synthetic_axis1_validation/_archive_voice_v1/`, with results in `results_voice_v1.json`. The accompaniment is byte-identical between voice versions: it is rendered first, from the same RNG stream.

## Cases

| id | tests | content |
|---|---|---|
| 01_major | major triads, chord-tone melody | C F G C ×2 + C, 100 BPM |
| 02_minor | minor harmony; major/minor quality | Am Dm E Am ×2 + Am. Pass A is quality-correct (G# over E; 9th over Am). Pass B has the same rhythm with C# over Am, F# over Dm (major 3rd over minor, T4) and G over E (minor 3rd over major, T3) |
| 03_extensions | seventh chords, 9 / 11 / 13 / ♯11 | Cmaj7 Am7 Dm7 G7 ×2 + Cmaj7. 11 extensions at T2, plus one 11 over the dominant (T3) |
| 04_conflicts | clashes, incompatible thirds | C F G C ×2 + C. Pass B replaces the first (held, 2-beat) note of each bar: C# over C and G# over G (♭9, T4); A♭ over F and E♭ over C (minor 3rd over major, T3). Rhythm and accompaniment are identical |
| 05_passing_neighbor | passing, neighbour, suspension, anticipation | Pass A: 0.24 s embellishments by step (F over C, B♭ over F, C over G passing; F# over C as a lower neighbour). Pass B: the same rhythm with chromatic notes reached by leap. Then a prepared suspension (F over F, re-articulated over C, resolving to E) and an anticipation (C sung over G, repeated over C) |
| 06_chord_changes | onset timing, duration weighting | notes starting ~0.12 s before, ~0.06 s after, or straddling a change, where the two chords give different tiers |
| 07_drumless_sections | beat coverage | C Am F G ×3 + C, 32.8 s. Drums only from 10.0 to 22.0 s |
| 08_tempo_70 / _120 / _180 | tempo octave, beat alignment | C Am F G progression at 70, 120 and 180 BPM, ~25.6 s each |
| 09_tuning_plus40 / _minus40 | tuning offset | case 01 material with everything (voice included) at +40 or −40 c |
| 10a_a_cappella | no accompaniment | case 01 vocal alone. The GT chords are the *intended* harmony, which is not sounded |
| 10b_weak_accompaniment | weak accompaniment | case 01 with the accompaniment and drums at −30 dB |

## Ground truth categories (frozen Table B, generated chords)

| category | notes |
|---|---|
| chord tone (T1) | 343 |
| extension (T2) | 13 |
| tension (T3) | 12 |
| clash (T4) | 6 |
| spans chords (two tiers, duration-weighted) | 6 |

Total: 380 notes. Per-case counts are in `ground_truth_validation.json`. Case 05's 8 tension notes are its 4 passing and neighbour tones, 2 of its chromatic-leap notes, the suspended F and the anticipating C. Its 2 clashes are the other 2 chromatic-leap notes.

**Symbolic vs subjective.** Categories are rule outcomes, not musical judgements. A passing tone is T3 by the table and legitimate by design (its `design_labels`); a T4 note is "clash" by the table, not "wrong" in any perceptual sense. No listening data exists.
