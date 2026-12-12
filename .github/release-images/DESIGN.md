# Release images

Images for GitHub release notes are rendered from a JSON spec with `render.py`. This directory holds only the design system. Release-specific specs and outputs stay outside the repository, for example in `.tmp/changelog-<version>/`.

```
uv run --locked python .github/release-images/render.py path/to/spec.json [-o out.png] [--browser path/to/msedge.exe]
```

The script writes `out.png` (2400×1192) and the generated `out.html` next to it. Exit code 0 means the layout check passed, 1 lists layout problems, and 2 rejects the spec. It needs Edge or Chrome and the app fonts in `src/puripuly_heart/data/fonts/`. Embed the PNG with `<img width="2400" height="1192" alt="…" src="…" />` in the release notes.

## Canvas and tokens

- The canvas is 1200×596 CSS px, rendered at 2× on a transparent background. A `#FDF1F0` panel fills it with a 32 px corner radius.
- Cards are white, use a 16 px radius and a soft shadow, and are padded 20 px by 24 px.
- Text is `#554847` and secondary text is `#746665`. The new or highlighted value is coral `#FF6B6B`; a compared value is `#EDE2DF`.
- The font is the app's NanumSquareRoundEB, with M PLUS Rounded 1c for Japanese and Resource Han Rounded for Chinese. The title and big numbers get a 1.2 px stroke (`--display-stroke`).
- Sizes: title 46, header stats 52, stat-card numbers 48, group headers 18, card titles 17, metric labels and values 12.

All values live in `tokens.css`; change them there, not in a spec.

## Layout

- A 4×2 bento grid sits under the title, with 56 px side margins and 12 px gaps. Cards span 1×1 or 2×2 only. Each card is roughly 1.2–1.8 times as wide as it is tall, never a strip.
- One idea per card: a title and one body. Never nest a grid or a table inside a card.
- Group headers, such as a model name, sit on the panel above their columns. When a spec has `stats` in the header, the header row moves down to make room.
- Fill every cell. Use a legend or a stat card for a spare cell instead of leaving a hole.

## Content rules

- Name the new model in coral in the header. Show the compared model as small secondary text, for example `vs Qwen3 ASR 1.7B`. Never put it in the card title or in parentheses.
- Show unfavorable results too. A comparison where the new model is worse stays in the image.
- Derive summary numbers from the card data. `mean_change` averages the relative change of one metric across every compare card; label it "Average …".
- Showcase cards have a title and a visual only, with no descriptive text.
- Reading guides sit under the text, in Korean, Chinese, Japanese order.
- Keep wording to the release-note tone: short, user-facing, no internal names.
- Record the source of every number in the spec's `sources` field.

## Spec

```json
{
  "title": "New local speech recognition",
  "sources": ["https://github.com/…/issues/603#issuecomment-…"],
  "stats": [{ "mean_change": "Latency", "label": "Average latency" }],
  "groups": [{ "col": 0, "name": "Cohere Transcribe 2 2B", "vs": "vs Qwen3 ASR 1.7B" }],
  "cards": [
    { "type": "compare", "group": "cohere-2b", "col": 0, "row": 0, "title": "English", "vs": null,
      "metrics": [{ "name": "Latency", "old": 227, "new": 148, "unit": "ms" }] },
    { "type": "stat", "col": 3, "row": 1, "items": [{ "mean_change": "Latency", "label": "Average latency" }] },
    { "type": "readings", "col": 0, "row": 0, "w": 2, "h": 2, "title": "Reading guides",
      "lines": [{ "lang": "ko", "runs": [["만나서", "mannaseo"], [" ", null], ["반가워요", "bangawoyo"]] }] },
    { "type": "showcase", "col": 2, "row": 0, "title": "Smooth caption motion",
      "html": "<div class=\"pill accent\">Where are you from?</div>" }
  ],
  "legend": { "col": 3, "row": 1, "items": [{ "tone": "old", "label": "Compared model" }, { "tone": "new", "label": "New model" }] }
}
```

- `stats` (optional) puts big numbers to the right of the title. Each item has a literal `value` or a `mean_change` metric name, plus a `label`.
- `compare` cards share a bar scale per metric within the same `group`. `unit` is `%` (two decimals) or any suffix such as `ms`; `decimals` overrides the precision.
- A `stat` card stacks up to two stat items in one cell.
- In `readings`, each run is `[text, reading]`; use `null` for text without a reading. `lang` is `ko`, `zh` or `ja`.
- A `showcase` card's `html` builds its visual from the primitives in `tokens.css`: `pill` (`faded`, `accent`), `inset` (`muted`), `balloon`, `badge` and `wave`.
- `legend` occupies one cell and takes `old` and `new` tones.

## Checks

`render.py` rejects a spec when a card leaves the grid, uses another span, or shares a cell. After rendering, the page measures every element and text run against the card's content box. It also checks the title, stats, headers and legend against the panel and against each other. Fix a reported problem in the spec or in `tokens.css` rather than hand-editing the generated HTML.
