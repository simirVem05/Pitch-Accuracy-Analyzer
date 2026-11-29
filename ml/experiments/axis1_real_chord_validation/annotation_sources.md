# Annotation sources — what exists for the 63-song store

Searched 2026-11-28. Only public dataset indexes and annotation files were downloaded; **no audio**. Each source went into its own scratch directory, was parsed as data only, and was never executed.

## Requirements

A usable source must be:
- human-made, independent of this project's algorithm and of any automatic chord recogniser
- time-aligned to a **recording**, not a chord chart
- the **same recording** as our file
- under a licence that permits this use

## Results by source

| Source | Licence | Kind | Coverage of our 63 songs | Usable? |
|---|---|---|---|---|
| **McGill Billboard 2.0** (index `billboard-2.0-index.csv`, md5 `c47d304c…aa`, 1,300 chart slots 1958–1991) | CC0 | expert chord transcriptions, time-aligned | **0**. Matching by title found only unrelated songs. Matching by artist found other titles (MJ "Beat It", "Human Nature"; Aretha "Chain of Fools"; Etta James "Stop the Wedding"; …), none of ours | no |
| **Isophonics** (C4DM) Beatles / Queen / Carole King / Zweieck / Michael Jackson | per-site terms (research) | expert chords, keys, segments | **"Billie Jean"** (Essential MJ, 292.96 s vs our 294.3 s): the MJ collection is **structural segmentation only**, so there are no chords. **"Feel Like A Natural Woman"** (Carole King, *Tapestry*): **segmentation only**, and 238.9 s against our 160.0 s, so a **different recording** (ours is almost certainly Aretha Franklin's). Queen: no "Love of My Life" | no |
| **Uspop2002** chord annotations (via ChoCo) | CC BY 4.0 (ChoCo) | expert chords | 0 (artist overlaps only: Mariah Carey, Stevie Wonder, Whitney Houston, Celine Dion, MJ, none of our titles) | no |
| **RWC-Pop**, **JAAH**, **Robbie Williams**, **Schubert Winterreise** (via ChoCo) | various | expert chords | 0 | no |
| **Chordify Annotator Subjectivity** | CC BY-NC-SA 4.0 | 4 annotators × 50 Billboard songs | 0 (a subset of Billboard) | no |
| Chord charts (Ultimate Guitar etc.) | proprietary | progressions without timing | — | not sufficient: not aligned to a recording |
| **Hooktheory TheoryTabs** (Sheet Sage release, `Hooktheory.json.gz`, SHA-256 `917b7cd58f5f4e07d6c36acf7bfad958c99ee05472dab3555399141094698e0c`, 26,175 tabs) | **CC BY-NC-SA 3.0** | **crowd-sourced human** melody + chord transcriptions of song sections, aligned to a YouTube upload (user anchors, plus an automatic beat-tracking refinement for many tabs) | **~30 songs have ≥ 1 tab** (list below) | **yes, as independent but unverified labels**, subject to the vocal-only alignment test in `protocol.md` |

## Hooktheory tabs matching our songs (by artist and song slug)

YouTube durations are the dataset's; ours are from `metadata.json`.

| our song_id | tabs | YouTube duration / ours | note |
|---|---|---|---|
| ariana_grande_into_you_official_video | 4 | 254.9 / 254.9 | |
| demi_lovato_stone_cold_audio_only | 2 | 188.7 / 188.7 | |
| i_have_nothing | 2 | 290.0 / 289.2 | key change in the song |
| you_raise_me_up | 1 | 289.0 / 290.3 | key change in the song |
| billiejean_mj_full_song | 4 | 295.8 / 294.3 | |
| black_beatles | 2 | 293.0 / 291.9 | |
| gotye_somebody_that_i_used_to_know_2015_remaster | 5 | 243.9 / 245.0 | |
| kelly_clarkson_because_of_you_audio | 4 | 222.5 / 221.1 | |
| kacey_musgraves_rainbow_official_audio | 1 | 214.9 / 215.4 | |
| mariah_carey_all_i_want_for_christmas_is_you | 4 | 235.0 / 235.3 | |
| post_malone_swae_lee_sunflower_… | 5 | 161.7 / 161.8 | |
| paramore_the_only_exception_audio | 4 | 267.4 / 267.1 | |
| miley_cyrus_party_in_the_u_s_a_audio | 3 | 201.0 / 205.3 | |
| ne_yo_so_sick | 1 | 211.3 / 209.0 | |
| norah_jones_don_t_know_why | 4 | 182.9 / 186.3 | one tab has no YouTube duration |
| one_dance_drake_full_song | 1 | 175.0 / 174.3 | |
| jeff_buckley_hallelujah | 2 | 416.7 / 414.2 | |
| love_of_my_life | 2 | 219.1 / 217.4 | one tab has no harmony |
| justin_bieber_baby_ft_ludacris | 1 | 219.0 / 212.1 | |
| if_i_ain_t_got_you_alicia_keys_hq_audio | 3 | 209.4 / 228.1 | |
| adele_hello | 4 | 366.9 / 295.6 | music video, long intro |
| bruno_mars_when_i_was_your_man_audio | 3 | 230.6 / 214.1 | music video |
| christina_aguilera_hurt_audio | 4 | 271.8 / 240.9 | music video |
| lady_gaga_million_reasons_official_audio | 4 | 252.2 / 201.5 | music video |
| don_t (Ed Sheeran) | 1 | 291.3 / 198.6 | music video |
| the_weeknd_starboy_audio_ft_daft_punk | 1 | 273.3 / 230.7 | music video |
| luis_fonsi_despacito_… | 2 | 281.5 / 240.1 | music video |
| marc_anthony_ahora_quien_… | 1 | 298.4 / 308.1 | |
| wild_thoughts | 1 | 215.5 / 204.2 | |
| work_rihanna_full_song | 2 | 454.1 / 219.4 | different (extended) video |
| tame_impala_let_it_happen_official_audio | 3 | 256.3 / 474.4 | **different edit** (radio vs album) |

**No coverage in any source:**
- amy_winehouse, at_last, celine_dion, chris_stapleton, ckay, dangerously_in_love, ella_langley, florence, floyymenor, frank_ocean, giveon, jazmine_sullivan, jennifer_hudson, jessie_j, john_legend, lately, luis_miguel, luther_vandross, michael_jackson_chicago, midas, miguel, no_ordinary_love, prince_royce, romeo_santos, sam_smith, sheila, teri_ore, tum_hi_ho, usher_burn, you_make_me_feel_like_a_natural_woman
- jingle_bells: tabs exist for the traditional tune, but no recording identity

Duration agreement is **not** taken as proof of identity. Every tab must pass the vocal-melody alignment test (`protocol.md`, `alignment_audit.md`).

## Licence handling

Hooktheory data is **CC BY-NC-SA 3.0** (attribution: Hooktheory TheoryTab contributors; dataset release by Donahue, Thickstun & Liang, "Melody transcription via generative pre-training", ISMIR 2022).

This evaluation is non-commercial research. The source copy and the derived, aligned label CSV live under the Git-ignored `data/experiment_archives/axis1_real_chord_validation/` and keep that licence; **they must not be shipped in the product or used commercially**. Only aggregate metrics and short illustrative excerpts (chord names at a few timestamps, attributed) appear in tracked reports.

## What would give verified ground truth

The Hooktheory labels are crowd-sourced. Verified labels need a listener with the original recordings to check or annotate passages in `annotation_template.csv` format. The workflow is in `ANNOTATING.md`; songs and passages are prioritized in `summary.md`.
