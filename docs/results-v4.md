# Evaluation of Phone v4

The seven-volume experiment reserved 166 chapters for testing, 150 for validation and 1,274 for training. Earlier holdouts kept their original assignments. The frozen model processed all 1,590 chapters individually. It emitted 22,207 quote groups, including 14,600 spoken lines. Against v3, 299 speaker assignments changed. V4 returned unknown for 918 groups. The volume pass verified UTF-8 ranges, source identity, cast membership and voice-evidence ranges. [Aggregate counts and measured outcomes](evaluation-v4.json) · [Reproducible partition](splits-v4.json)

## Speaker test

The primary review used one dialogue-rich test chapter from each volume. It contained 138 clear speaker identities, two ambiguous utterances and five quoted mentions. Two AI editorial readings agreed on the 33 speakers and two mentions in their 35-group overlap. The seven chapters were selected for dialogue density. These scores estimate performance on that sample.

| Exact spans and correct speaker | Phone v3 | Phone v4 | Qwen 9B |
|---|---:|---:|---:|
| All clear groups | 125/138 | 126/138 | 137/138 |
| Untagged speech | 71/82 | 72/82 | 81/82 |
| Speeches of at least 40 words | 32/35 | 32/35 | 35/35 |
| Entire same-speaker runs correct | 2/5 | 2/5 | 5/5 |

V4’s exact quote detection precision was 138/139 and recall was 138/140. It assigned names on 138/139 detected groups. The error range was 7.25–8.70 wrong speakers per 100 named assignments depending on how the two ambiguous references are counted. The correct name was present for all 136 clear, exactly detected utterances. Seven of the twelve misses came from a single chapter. V4 repeatedly switched away from someone still speaking. A secondary experiment learned turn continuity from 3,157 labeled speech groups. Its strongest validation setting tied the deployed pipeline and stayed experimental.

## Voice test

On 133 checkable lines the correct speaker and correct voice reached the same quote 110 times, up from 96 for v3. A separate set of 59 clear character references in 31 held-out chapters yielded 45 correct, five wrong and nine unresolved hints for v4. V3 gave 34 correct, four wrong and 21 unresolved. V4 correctly resolved 17/30 female references and 28/29 male references. These measure text-supported character defaults and their assignment to dialogue.

## Training and operating point

The ranker learned from PDNC, LitBank, RiQuA and local author-specific data. The expanded fit included 15,130 candidate-covered PDNC examples and 1,402 LitBank rows. The author fit used 1,837 RiQuA relations, existing editorial readings, 198 additional AI-read examples, 486 local Qwen teacher labels and automatically labeled narrative cues. The best author checkpoint was epoch one. Validation selected a neural blend of 0.35 and a narrative cue weight of 1.5. The three successful training phases took 633.5 seconds and peaked at 2.84 GiB of PyTorch-allocated CUDA memory on an RTX 4070 Ti Super. The full-volume pass took 338.6 seconds for v3 followed by 205.7 seconds for v4 rescoring and voice hints on the same PC. [Model and data provenance](../reference/phone_v4/README.md)
