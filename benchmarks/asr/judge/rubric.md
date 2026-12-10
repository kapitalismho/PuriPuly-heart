# Rubric

## Meaning axis

Compare what a listener would understand from the hypothesis with the reference and `meaning_note`.

- `preserved`: every proposition, participant, name, quantity, polarity, modality and speech act of the reference is conveyed, and nothing meaningful is added.
- `changed`: a listener relying on the hypothesis would understand something different, miss meaningful content, or receive meaningful content that the reference does not contain.
- `unjudgeable`: `meaning_status` is `uncertain`, or whether the difference changes meaning depends on information that the reference and annotations do not establish.

Check each of these and cite the matching `error_categories` value when it is violated:

- `proposition`: who did what to whom, when and where; a different or garbled predicate, subject or object.
- `name`: people, places, organizations, products and other named entities, including a wrong or unrecognizable name.
- `quantity`: numbers, counts, prices, dates, times, durations and units.
- `negation`: polarity reversed or lost (for example ない / る, ません / ます).
- `modality`: possibility, necessity, obligation, permission, intention, desire, request, hearsay or conjecture (for example かもしれない, なければならない, たい, てください, そうだ, らしい), and tense or aspect when they change the meaning.
- `speech_act`: question versus statement, request versus report, agreement versus disagreement, greeting, backchannel or exclamation. Punctuation alone can change the speech act: a question that becomes an assertion, or a false boundary that changes what a clause means, is a meaning change when the words do not otherwise make the intent clear.
- `omission`: meaningful content in the reference is missing, including a hypothesis cut off before the end of the reference's content.
- `addition`: meaningful content not in the reference is inserted, including hallucinated words or repeated clauses that change what is said.
- `wrong_language`: the hypothesis is in another language or script system in a way that changes or loses the content.
- `other`: any other meaning change; explain it in the reason.

Treat these as harmless when they do not change what a listener understands:

- Orthographic variants: kanji / hiragana / katakana choice, okurigana, old and new character forms, full-width and half-width characters, and long-vowel marks (ー) versus vowel letters.
- Numeric variants with the same value: ３, 3 and 三; 10時 and 十時.
- Optional fillers, hesitations and discourse particles that carry no content, such as えー, えっと, あの(ー), その, まあ, なんか, ね, よ when their presence or absence does not change stance or intent.
- Disfluencies and self-repairs, as long as the intended final content is conveyed.
- Small particle or conjugation differences that a listener would read with the same meaning.
- Missing or extra optional commas. Punctuation alone is a meaning error only when it changes a proposition or speech act as described above.

A filler or particle that carries meaning in context is not optional: an answering はい or いいえ, a sentence-final か marking a question, or ね/よ that turns an assertion into a request for confirmation where the note says so.

## Punctuation axis

Judge Japanese sentence punctuation `、` `。` `？` `！` in the hypothesis for caption readability and intent, using the reference and `punctuation_note`. Treat these width and script forms as equivalent: `？` and `?`, `！` and `!`, `、` `，` and `,`, `。` `．` and `.`. The ellipsis forms `…`, `...` and `・・・` are equivalent.

Several styles are valid. Do not require the hypothesis to copy the reference's punctuation exactly:

- Comma placement may differ when each comma falls at a natural phrase or clause boundary; an optional comma may be missing.
- A caption may end without a final `。`.
- A grammatically clear question (for example one ending in か, の, かな, でしょうか, or a WH-word construction) may end with `？` or `。`. Do not penalize a valid alternative ending.
- `！` versus `。` on an exclamation or greeting is a style choice unless the note says the sentence type matters.

Labels:

- `acceptable`: the punctuation supports reading the caption and does not change the reference's intent, allowing the valid styles above.
- `readability_issue`: punctuation makes the caption harder to read without changing intent, for example a comma inside a word or a tight phrase, doubled or stray marks, or several sentences run together with no boundary.
- `intent_changed`: punctuation changes the sentence type, boundaries or completeness that the reference and note establish, for example a question that is only marked as a question by punctuation becoming a statement, a statement marked as a question, a period that closes speech the note says is unfinished, or a boundary that splits a clause so that it reads differently.
- `unjudgeable`: `punctuation_status` is `unassessable`, the note does not establish the intent needed to decide, or the hypothesis's words differ so much from the reference that its punctuation cannot be aligned with the reference's intent.

Judge the punctuation that the hypothesis actually contains, even when its words contain errors, as long as it can be aligned with the reference. Cite every applicable `error_categories` value:

- `insertion`: a mark inserted where none belongs.
- `deletion`: a needed mark missing (not an optional comma or a missing final `。`).
- `incorrect_ending`: a wrong sentence-final mark that is not one of the valid alternatives.
- `question_lost`: a question loses the marking that conveys its question status.
- `false_question`: a non-question is marked as a question.
- `false_closure`: unfinished, trailing or continuing speech is closed as a complete sentence.
- `false_boundary`: a boundary splits a phrase or clause, or joins material so that it reads differently.
- `missing_boundary`: sentences run together where a boundary is needed for reading.
- `other`: any other punctuation problem; explain it in the reason.
