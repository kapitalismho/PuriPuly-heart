# Photo translation benchmark

Use the same photos to distinguish provider responses, parsing, typesetting and presentation. Run `uv run --locked python -m benchmarks.photo --help` from the repository root. Capture, parsing and replay use the [release core](../../docs/verification.md#running-from-source) by default; `PHOTO_CORE_EXECUTABLE` selects another build.

## A round

[Select](select.py) freezes the study, input hashes, dated prices and comparison variants in a new private directory. Use the authorized manifest outside the checkout. A new selection or study needs a new round. Keep the original responses and ledger; derived stages can be repeated from them.

| Question | What to hold fixed |
| --- | --- |
| Did a [prompt or schema](profiles.py) improve the response? | Send identical prepared JPEG bytes to each arm. Compare parse failures, timing, usage and cost as well as the translated content. |
| Did the renderer improve? | [Render](render.py) the same parsed blocks and original image with each build. A different translation changes the experiment. |
| Which result do people prefer? | [Blind review](review.py) hides variant identities. An informed regression review is not a preference study. |
| Did the app produce the same pixels? | [Replay](replay.py) serves a cached answer locally at its recorded pace through the real core and offscreen renderer. This cannot establish headset interaction or readability. |

For masking and placement, see [offline rendering](../../src/puripuly_heart/overlay/README.md#offline-rendering). Check the [running app](../../docs/verification.md#choosing-an-observation) for consent, delivery and the actual display.

## Privacy and spending

Only [capture](capture.py) spends provider requests. Use owner-approved paid credentials. Pass environment variable **names**, never keys. Keep raw photos, local paths, names, translations, responses and rounds out of Git and GitHub. Share aggregate results only. Tests use synthetic inputs and no paid services.

`--max-requests` limits the entire round across invocations. Every start counts, including failures, cancellations and interruptions. Never reset the ledger to retry. A resumed capture must match the original image digest. For typesetting alone reuse cached responses.

Estimated cost uses the study's dated rates and recorded usage. A missing rate or receipt means unknown, not free. Keep incomplete and failed cases visible in comparisons.
