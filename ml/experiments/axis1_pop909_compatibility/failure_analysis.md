# Failure analysis — where rules and data disagree, and why

**How to read this:**
- Positions are POP909 beats from the start of the piece, with the 4/4 bar number (beat ÷ 4 + 1).
- "Function" uses the local key signature (major/minor only).
- The examples are random draws from the dev split (seeded), not cherry-picked extremes.
- **Every example is a composer's choice under a human chord annotation, not a judgement of fit.**

## 1. The static table cannot see harmonic function

**♭7 over a major triad that functions as a secondary dominant.**
- piece 815 (逍遥叹), beat 189.5 (bar 48): E held 1.2 beats over F# major, the major II (V/V) in E major
- piece 225 (半情歌), beat 237 (bar 60): B♭ held 1 beat over C major, the major II in B♭

In both, the ♭7 is the chord's own dominant seventh, a stable sonority (F#7, C7). Table B gives T3 everywhere. D_key falls back to B because the chord is not diatonic. Across the corpus, the ♭7 over a major triad is used most over secondary dominants (13.8% of melody time over II-major, 17.8% over III-major), and least over the diatonic V in major (2.3%).

**maj7 over IV vs over I.**
- piece 250 (哭砂), beat 730 (bar 183): F# held 2 beats over G (IV in D)
- piece 401 (想太多), beat 48.5 (bar 13): E♭ = D# over E (IV in B)

Over IV the maj7 is the key's third and is used freely: 10.1% of melody time, SR 0.49–0.65. Over I it is the leading tone and rare (1.3%). B's single T2 can't express that; C's band [T4..T2] at least flags it.

## 2. A diatonic tone is not automatically a stable one

**♯11 over IV.**
- piece 480 (放过), beat 152.25: E passing F→D over B♭ (IV in F)
- piece 490 (旋木), beat 192.25: C# passing D→B over G (IV in D)

The note is diatonic to the key (lydian over IV), yet 63–71% of occurrences are textbook passing or neighbour tones and few are held. That supports experiment 6's T3, and contradicts D_key's diatonic → T2 reading.

## 3. Possible annotation or transcription problems behind "unexplained" notes

**♭3 over a major chord, sustained.**
- piece 065 (不要再来伤害我), beat 95 (bar 24): G held 1 beat over E major (V in A minor)
- piece 832 (重生), beat 54.5 (bar 14): A♭ held 1.3 beats over F major (II in E♭)

Over V in minor, G natural over E major is the blue/modal ♭3 against the chord's G#, a clash unless blues-inflected. In the E♭ example, a sustained A♭ over F *major* may mean the harmony is really F minor (ii) and was annotated or voiced as major.

This cell (506 dev notes) is 92% textbook-unexplained and fairly often held (SR 0.50), which is not the profile of an ornament. **Possible explanations:**
- blue notes
- chord-annotation errors
- a minor chord voiced without its third in the piano

The data cannot separate them, so the static T3 was left alone (its CST range allows only T3).

**The natural 6 over a minor triad, held.**
- piece 894 (你要的爱), beat 16.5: A held 1.4 beats over C minor (v in F major)
- piece 703 (算了), beat 44.5: A held 2 beats over C minor (iv-minor, borrowed, in G major)

Both are the minor-6 sonority (Cm6), a recognised colour; the second is the classic iv6 of pop. The dev SR is high (0.55), and over borrowed iv in major it exceeds the chord-tone rate (1.21). On holdout, however, SR is 0.28 and inconsistent across functions. The pre-registered promotion failed condition (ii). **Plausible, function-dependent, not established.**

## 4. Stepwise melodies make extensions look like passing tones

**The 9 over a major triad.**
- piece 772 (记事本), beat 270: A passing G→B over G (I in G)
- piece 273, beat 152.75: G passing F→A over F (III in D minor)

The 9 is the scale step between root and third, so in stepwise melodies it often *is* a passing tone. Its low SR (0.19) then reflects melodic style, not instability. The SR-based scan wanted to demote it to T3, which would contradict add9 practice (scenario EX1).

**This is the core reason the structural index failed:** how a tone is *used* conflates where it sits in the scale with how stable it is.

## 5. Geometry-only context rules forgive arbitrary notes

- **ESCAPE** (step in, leap out the other way) lifts alternative pitch classes about twice as often as sung notes. Any wrong note followed by a leap satisfies it.
- **PASSING and NEIGHBOR** forgive about 2.4–2.5% of textbook-unexplained alternatives, more than on synthetic phrases (1.0% / 0.7%). POP909's stepwise melodies give many substitutions a stepwise frame by accident.
- **SUSPENSION and ANTICIPATION**, which require the sung note itself to prepare or repeat, stay near 0.01%.

## 6. Seconds-based duration limits change with tempo

The same symbolic melody, judged at an assumed tempo:

| assumed tempo | 0.35 s limit in beats | passing/neighbour tones inside it | recall of D | forgiveness |
|---|---|---|---|---|
| 70 BPM | 0.41 beat | 63% | 0.51 | 3.3% |
| 130 BPM | 0.76 beat | 95% | 0.72 | 5.3% |

A beat-relative limit removes the dependence, but it shifts the risk to beat-tracking errors in the audio pipeline (experiment 5: partial and tempo-octave beat tracks).

## 7. What the corpus cannot test

- ♭5 over power and sus4 chords: no occurrences
- ♭5 over sus2: 50 notes
- diminished cells: about 100 notes each
- **no-chord** passages
- **real-tempo** durations
- **modes** beyond major/minor
- **any listener judgement**
