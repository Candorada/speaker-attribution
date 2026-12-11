# Read the chapter JSON

The top-level speaker schema is `speaker-attribution.mobile.v1`. Full-chapter voice review adds `voice_revision`, `voice_events` and `voice_state`. The output contains `book`, `chapter` and `source_sha256` so clients can match a result to the exact input bytes. [Complete example](../examples/sample.json)

| Key | Application use |
|---|---|
| `cast` | Index inferred characters by `id`; display their names and accepted aliases. A false positive can appear even without dialogue. |
| `proposed_aliases` | Suggestions for review. Keep ambiguous proposals separate until accepted. |
| `quotes[].spans` | One or more half-open UTF-8 byte intervals. An interrupted quote keeps all its intervals under one quote ID. |
| `kind` | `speech`, `thought` or `system`. |
| `speaker_id`, `speaker_label`, `status` | Stable book-scoped ID and display text for an assigned result. An unknown speaker has a null ID. Preserve that outcome when rendering or speaking a line. |
| `candidates`, `confidence`, `unknown_probability` | Named proposals and the explicit unknown slot, plus model decision scores. The top score can belong to a candidate that fell below the decision threshold. These scores are uncalibrated. |
| `state` | Opaque speaker history for the next consecutive chapter of the same book. |
| `voice_state` | Separate text evidence accumulated for voice decisions. A user-selected voice can be stored in your app under the stable character ID. |

## Display the original spans

Use the original UTF-8 byte sequence for slicing. Rewrapping paragraphs, changing line endings or normalizing Unicode before applying the offsets can highlight the wrong text. A JavaScript UTF-16 string index is a different unit. Here is the interrupted line in the included example.

```python
import json
from pathlib import Path

raw = Path("examples/sample.txt").read_bytes()
result = json.loads(Path("examples/sample.json").read_bytes())
quote = next(q for q in result["quotes"] if len(q["spans"]) > 1)
parts = [raw[a:b].decode("utf-8") for a, b in quote["spans"]]
print(quote["speaker_label"], parts)
```

## Interpret voice evidence

A quote or cast entry can carry `voice_default`, `gender_hint`, `voice_basis`, `voice_provisional` and `voice_evidence`. A linked cue includes its chapter and UTF-8 interval; a probable link can include a model score. An aggregate chapter estimate has a null cue pointer and reports supporting counts. The `voice_events` list names the inferred character, form, reason, source interval, score and byte position at which the evidence becomes available.

With `chapterReview: true`, a later sentence can clarify an earlier line. With `false`, the streaming policy uses evidence available through that line. A singular-they cue can yield provisional male playback under the supplied policy while leaving the gender hint null. Name hints are optional and off by default. Keep playback voices and user overrides in the host app.
