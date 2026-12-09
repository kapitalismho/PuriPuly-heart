# Caption reading aids

Enable Japanese furigana, Korean romanization, or Mandarin pinyin separately in **Settings → General**. All three are off by default. They help read finalized captions; they do not change the original or translated text, translation requests, conversation text, or VRChat chatbox output.

## Japanese dictionary

Selecting Japanese furigana starts a dictionary download if the managed dictionary is missing. Open **Model management** beside the reading settings to see progress, cancel, or retry. This entry is available even when speech recognition uses a remote provider.

The app downloads verified UniDic-lite dictionary data from PyPI's file service, not Python packages. Caption text is not sent for this download. Normal captions remain available while the dictionary downloads, initializes, or is unavailable. A failed or cancelled download can be retried through Model management. An installed dictionary is reused after restart. Turning furigana off keeps the installed data; turn it off before deleting the dictionary through Model management.

Korean and Mandarin do not need this dictionary download.

## Which text gets readings

- Each translation uses its own requested target language, including a second translation target.
- Speech originals use available detected-language evidence or language runs. Without that evidence, an explicitly selected single source language is retained for that speech session.
- Manual text uses the primary source language selected when it was submitted. A later dropdown change does not relabel the submitted text.
- Automatic or multilingual originals without reliable evidence use only identifiable script spans. Han-only text such as `東京` cannot establish Japanese versus Mandarin by itself and may remain unannotated.
- Shared originals use their associated context, not the local microphone's language setting.

An unresolved original does not prevent readings on a translation whose target language is known. Readings appear only for languages you enabled.

## Presentation

Readings sit below their source words or spans on desktop and VR captions, and in the main app's caption and History views. Existing source/translation visibility and swap choices still apply. Either the main caption or the secondary caption can have readings; both can have them when space permits.

Desktop and VR overlays keep their two-slot window size. A caption that needs readings caps its main font at 90% of the selected preset, without reducing an already smaller width-fitted font again. The secondary and reading fonts keep their ordinary sizes. The layout uses available padding before omitting readings, while retaining the two-main-line and one-secondary-line budgets.

If readings still cannot fit, the affected role's readings are omitted rather than removing a base line or enlarging the window. When both roles compete for space, secondary readings take priority, then primary readings if those fit instead. This does not change the underlying caption text. With readings off, ordinary caption layout is unchanged.

At desktop medium size, the ordinary primary and secondary reading sizes are 22 px and 18 px, with an 18 px desktop minimum. The main-caption cap does not also shrink its reading. The main app's caption and History views keep their ordinary text sizes and can use additional height for readings.

The base caption appears without waiting for a reading. A delayed reading may rearrange words once within the reserved caption area, but does not restart the caption's display time or an ongoing scroll. Text and readings wrap together. If a complete pair cannot fit on a fresh line, the base text remains available without that reading. Clipped or hidden source text does not acquire a visible reading.

History retains the available translation targets. The Dashboard keeps its existing single-caption presentation rather than adding a target carousel. Reading results are shared across views instead of being regenerated while drawing each view.

## Limits

These are local dictionary/conversion aids, not another pronunciation-model request. Japanese names and ambiguous words can have different readings. Mandarin uses dictionary tones rather than a complete spoken tone-sandhi model. Korean romanization handles common pronunciation changes but is not complete Revised Romanization or a pronunciation authority for names and lexical exceptions; for example, the converter's `알약 → aryak` is a known inaccurate result.

Whitespace, punctuation, Latin text, emoji, and standalone Korean jamo remain part of the original text. Unsupported text, unavailable data, or a conversion failure leaves an ordinary caption rather than replacing it with an error or guessed reading.

For verification boundaries, see [captions and output](verification.md#captions-and-output). Related work: [reading aids in issue #593](https://github.com/kapitalismho/PuriPuly-heart/issues/593) and [caption motion and fixed-panel integration in issue #540](https://github.com/kapitalismho/PuriPuly-heart/issues/540).
