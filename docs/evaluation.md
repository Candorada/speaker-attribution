# Evaluation and model provenance

## Speaker attribution

Phone v3 combines a native proposal model with a ranker adapted from deepset's MiniLM SQuAD2 checkpoint. The neural ranker uses a new candidate-scoring head, marked candidate text, chapter retrieval and turn history. The native forest includes learned character-name priors scoped to a trained book identifier. Set an app-defined identifier for each book. A stable identifier also keeps character IDs and book history consistent. [Checkpoint notice](../Packages/SpeakerAttribution/NOTICE.txt)

The author-specific experiment fitted on 72 chapters and selected settings on 12 validation chapters. It evaluated 16 held chapters from the supplied volume plus 12 additional held chapters. Those sets started with empty history at each gap in chapter numbering. The reference decisions were saved AI editorial readings. The thresholds and weights were frozen for evaluation. Private chapter files and the saved review records stay in the local experiment.

| Metric on the 28 held chapters | Phone v3 |
|---|---:|
| Correct ordered UTF-8 spans, kind and named reference speaker | 422 / 448 |
| Spoken dialogue with correct spans, kind and speaker | 243 / 265 |
| Explicit / pronominal / untagged speech correct | 34 / 37 · 39 / 43 · 170 / 185 |
| Thoughts / system messages correct | 110 / 110 · 69 / 73 |
| Exact quote detection precision / recall | 99.34% / 100% |
| Reference speaker present in returned candidates | 444 / 448 |
| Emitted groups with an assigned name | 447 / 458 |
| Wrong assignments per 100 named | 5.15–5.59 |
| Confirmed false alias merges / explicit merges | 0 / 0 |

Two assigned groups had unresolved reference speakers, producing the range in the error rate. The 100-chapter continuous read matched 1,507/1,580 known-speaker groups and includes the training chapters.

## Other authors

On the four held-out Project Dialogism Novel Corpus books, Phone v3 got the exact quote group and reference speaker on **561/3,714 (15.1%)**. It matched 1,648 exact quote groups, including only 154 of 1,285 interrupted groups. This evaluation required an exact match to the ordered byte spans and a unique PDNC character identity. It exposes substantial limits on transfer to different formatting and authors. [PDNC at the evaluated revision](https://github.com/Priya22/project-dialogism-novel-corpus/tree/e507a27b89a85c1e9710a897ad0b3f5a9ad73dc4)

## Pronoun links and voice hints

In the 12-chapter author-specific diagnostic, each independent scan started with an empty history and an inferred cast. The sample covered the first eight gendered narration pronouns and first two quotes per chapter. The combined speaker-and-voice decision matched the reference on 20/24 sampled quotes. For pronoun ownership, 25 of the 96 references were linked, all to the expected character. The remaining 71 had no accepted link. The samples repeatedly involve the same protagonists, and the reference readings came from a coding agent.

The voice models also used book-disjoint LitBank supervision with 61 training books and 16 validation books. In a separate diagnostic supplied with annotated cast aliases and quote boundaries, the combined pronoun linkers assigned 663 of 1,729 annotated narration pronouns and got the owner right on 560. This was a repeated run on 23 held books after changes informed by synthetic controls. In the character-level diagnostic, the direct and chapter-estimate models agreed with the pronoun-derived reference on 55 of 56 scorable assigned characters across 72 labeled characters. Those two diagnostics measure different decisions and supply more input information than a raw-chapter scan. [LitBank attribution](../Packages/BookVoiceHints/Licenses/LitBank.md) · [GAP attribution](../Packages/BookVoiceHints/Licenses/GAP.md)
