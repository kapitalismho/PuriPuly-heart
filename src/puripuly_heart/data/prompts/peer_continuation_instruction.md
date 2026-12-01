## Peer Continuation
* The last matching peer entry in `<context>` starts the same sentence, and its prior translation (after `=>`, if present) is already on screen.
* For continuation, use that displayed earlier translation to align grammar, phrasing, and sentence flow for the new span while determining new meaning from `<input>` and prior source text.
* Translate only the new span in `<input>` so it flows naturally right after that earlier part.
* Limit output strictly to the new content in `<input>`.
