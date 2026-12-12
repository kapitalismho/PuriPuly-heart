# Caption reading aids

Japanese furigana, Korean romanization and Mandarin pinyin are separate options in **Settings → General**, all off by default. They annotate finalized captions on the Dashboard, History and overlays without changing caption text, translation requests or chatbox output.

## Japanese dictionary

Furigana needs the UniDic-lite dictionary. Enabling it downloads verified data from PyPI's file service if it is missing; no caption text is sent. Follow, cancel or retry the download in **Model management**. Captions keep working while the dictionary is unavailable. Turning furigana off keeps the data; turn it off before deleting the dictionary. Korean and Mandarin need no download.

## Which language is used

Translations use their requested target language. Speech uses detected-language evidence, otherwise the selected single source language. Manual text keeps the language selected when it was submitted. Without reliable evidence only identifiable scripts are annotated, so Han-only text such as `東京` may stay unannotated.

## Layout

Readings sit below their words. Overlays keep their two-slot size: a caption with readings caps its main font at 90% of the preset. If readings still cannot fit, they are omitted rather than base text, with secondary readings taking priority. Captions appear without waiting for readings; a late reading does not restart display time or motion.

## Limits

These are local dictionary conversions. Names and ambiguous words can be read differently, Mandarin uses dictionary tones without full tone sandhi, and Korean romanization covers common sound changes but is not authoritative. Unsupported text or a conversion failure leaves an ordinary caption.

For verification, see [reading aids](verification.md#caption-motion-and-reading-aids).
