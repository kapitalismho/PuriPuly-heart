from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FONT_DIR = REPO / "src" / "puripuly_heart" / "data" / "fonts"
FONTS = {
    "Nanum": "NanumSquareRoundEB.ttf",
    "PuriJA": "MPLUSRounded1c-Bold.ttf",
    "PuriZH": "ResourceHanRoundedCN-Bold.ttf",
}
WIDTH, HEIGHT, SCALE = 1200, 596, 2
MARGIN, GAP, COLS, ROWS = 56, 12, 4, 2
COL_W = (WIDTH - 2 * MARGIN - (COLS - 1) * GAP) / COLS
TOP_PLAIN, BOTTOM = 130, 540
GROUPED = {True: (126, 156), False: (114, 146)}
BAR_MAX = 140
SPANS = {(1, 1), (2, 2)}
BROWSER_CANDIDATES = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
)
LAYOUT_CHECK = """
document.fonts.ready.then(() => {
  const issues = [];
  const tol = 1;
  const inside = (a, b) => a.left >= b.left - tol && a.right <= b.right + tol && a.top >= b.top - tol && a.bottom <= b.bottom + tol;
  const box = (e) => `[${Math.round(e.left)},${Math.round(e.top)} ${Math.round(e.right)},${Math.round(e.bottom)}]`;
  const hit = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
  const panel = document.querySelector(".panel").getBoundingClientRect();
  document.querySelectorAll(".card").forEach((card) => {
    const s = getComputedStyle(card);
    const r = card.getBoundingClientRect();
    const box_ = {
      left: r.left + parseFloat(s.paddingLeft), right: r.right - parseFloat(s.paddingRight),
      top: r.top + parseFloat(s.paddingTop), bottom: r.bottom - parseFloat(s.paddingBottom),
    };
    card.querySelectorAll("*").forEach((el) => {
      const e = el.getBoundingClientRect();
      if (e.width && e.height && !inside(e, box_)) {
        issues.push(`${card.dataset.id}: ${el.className || el.tagName.toLowerCase()} ${box(e)} leaves the card content box ${box(box_)}`);
      }
    });
    const walker = document.createTreeWalker(card, NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      if (!node.textContent.trim()) continue;
      range.selectNodeContents(node);
      const e = range.getBoundingClientRect();
      if (!inside(e, box_)) {
        issues.push(`${card.dataset.id}: text "${node.textContent.trim().slice(0, 40)}" ${box(e)} leaves the card content box ${box(box_)}`);
      }
    }
  });
  const loose = [...document.querySelectorAll(".title, .stats, .head, .legend")];
  loose.forEach((el) => {
    if (!inside(el.getBoundingClientRect(), panel)) issues.push(`${el.className} ${box(el.getBoundingClientRect())} leaves the panel ${box(panel)}`);
  });
  const blocks = [...loose, ...document.querySelectorAll(".card")];
  for (let i = 0; i < blocks.length; i++) {
    for (let j = i + 1; j < blocks.length; j++) {
      if (hit(blocks[i].getBoundingClientRect(), blocks[j].getBoundingClientRect())) {
        issues.push(`${blocks[i].dataset.id || blocks[i].className} overlaps ${blocks[j].dataset.id || blocks[j].className}`);
      }
    }
  }
  document.getElementById("layout-report").textContent = JSON.stringify(issues);
});
"""


class SpecError(ValueError):
    pass


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def card_box(card: dict, top: float) -> tuple[float, float, float, float]:
    col, row = card["col"], card["row"]
    w, h = card.get("w", 1), card.get("h", 1)
    if (w, h) not in SPANS:
        raise SpecError(f"card {card.get('title')!r}: span {w}x{h} is not one of {sorted(SPANS)}")
    if col < 0 or row < 0 or col + w > COLS or row + h > ROWS:
        raise SpecError(f"card {card.get('title')!r}: outside the {COLS}x{ROWS} grid")
    row_h = (BOTTOM - top - (ROWS - 1) * GAP) / ROWS
    left = MARGIN + col * (COL_W + GAP)
    y = top + row * (row_h + GAP)
    return left, y, w * COL_W + (w - 1) * GAP, h * row_h + (h - 1) * GAP


def fmt_value(value: float, unit: str, decimals: int | None) -> str:
    if unit == "%":
        return f"{value:.{2 if decimals is None else decimals}f}%"
    places = 0 if decimals is None else decimals
    return f"{value:,.{places}f} {unit}".rstrip()


def fmt_change(percent: float) -> str:
    rounded = round(percent)
    return f"\u2212{abs(rounded)}%" if rounded < 0 else f"+{rounded}%"


def mean_change(spec: dict, metric: str) -> float:
    changes = [
        (m["new"] / m["old"] - 1) * 100
        for card in spec["cards"]
        if card["type"] == "compare"
        for m in card["metrics"]
        if m["name"] == metric
    ]
    if not changes:
        raise SpecError(f"mean_change: no compare metric named {metric!r}")
    return statistics.mean(changes)


def metric_scales(spec: dict) -> dict[tuple[object, str], float]:
    scales: dict[tuple[object, str], float] = {}
    for card in spec["cards"]:
        if card["type"] != "compare":
            continue
        for m in card["metrics"]:
            key = (card.get("group"), m["name"])
            scales[key] = max(scales.get(key, 0.0), m["old"], m["new"])
    return scales


def render_compare(card: dict, scales: dict[tuple[object, str], float]) -> str:
    parts = []
    for m in card["metrics"]:
        top = scales[(card.get("group"), m["name"])]
        bars = []
        for tone in ("old", "new"):
            width = max(6.0, m[tone] / top * BAR_MAX)
            label = fmt_value(m[tone], m["unit"], m.get("decimals"))
            bars.append(
                f'<div class="pair"><div class="bar {tone}" style="width:{width:.1f}px"></div>'
                f'<span class="val {tone}">{esc(label)}</span></div>'
            )
        parts.append(
            f'<div class="metric"><div class="name">{esc(m["name"])}</div>{"".join(bars)}</div>'
        )
    return "".join(parts)


def render_readings(card: dict) -> str:
    lines = []
    for line in card["lines"]:
        runs = []
        for text, reading in line["runs"]:
            runs.append(
                esc(text) if reading is None else f"<ruby>{esc(text)}<rt>{esc(reading)}</rt></ruby>"
            )
        lines.append(f'<div class="reading-line {esc(line["lang"])}">{"".join(runs)}</div>')
    return f'<div class="readings">{"".join(lines)}</div>'


def render_stat(item: dict, spec: dict) -> str:
    if "mean_change" in item:
        value = fmt_change(mean_change(spec, item["mean_change"]))
    else:
        value = item["value"]
    return f'<div class="stat"><div class="num">{esc(value)}</div><div class="label">{esc(item["label"])}</div></div>'


def render_card(card: dict, index: int, top: float, spec: dict, scales: dict) -> str:
    left, y, w, h = card_box(card, top)
    kind = card["type"]
    title = card.get("title")
    head = ""
    if title is not None:
        vs = f'<span class="vs">{esc(card["vs"])}</span>' if card.get("vs") else ""
        head = f'<div class="card-title">{esc(title)}{vs}</div>'
    if kind == "compare":
        body = render_compare(card, scales)
    elif kind == "readings":
        body = render_readings(card)
    elif kind == "showcase":
        body = f'<div class="stage">{card["html"]}</div>'
    elif kind == "stat":
        body = "".join(render_stat(item, spec) for item in card["items"])
    else:
        raise SpecError(f"unknown card type {kind!r}")
    extra = " stat-card" if kind == "stat" else ""
    style = f"left:{left:.1f}px; top:{y:.1f}px; width:{w:.1f}px; height:{h:.1f}px"
    return f'<div class="card{extra}" data-id="card {index + 1}" style="{style}">{head}{body}</div>'


def render_legend(legend: dict, top: float) -> str:
    left, y, w, h = card_box({**legend, "title": "legend"}, top)
    rows = "".join(
        f'<div class="row"><div class="bar {esc(item["tone"])}"></div>{esc(item["label"])}</div>'
        for item in legend["items"]
    )
    return (
        f'<div class="legend" data-id="legend" style="left:{left + 24:.1f}px; top:{y:.1f}px; '
        f'height:{h:.1f}px; justify-content:center">{rows}</div>'
    )


def check_cells(spec: dict, top: float) -> None:
    taken: dict[tuple[int, int], str] = {}
    blocks = list(spec["cards"]) + ([spec["legend"]] if spec.get("legend") else [])
    for block in blocks:
        card_box({**block, "title": block.get("title", block.get("type", "legend"))}, top)
        for c in range(block["col"], block["col"] + block.get("w", 1)):
            for r in range(block["row"], block["row"] + block.get("h", 1)):
                name = block.get("title") or block.get("type") or "legend"
                if (c, r) in taken:
                    raise SpecError(f"{name!r} and {taken[(c, r)]!r} share cell col {c}, row {r}")
                taken[(c, r)] = name


def build_html(spec: dict) -> str:
    groups = spec.get("groups", [])
    head_top, top = GROUPED[bool(spec.get("stats"))] if groups else (None, TOP_PLAIN)
    check_cells(spec, top)
    scales = metric_scales(spec)
    faces = "".join(
        f'@font-face {{ font-family: "{family}"; src: url("{(FONT_DIR / name).as_uri()}"); }}\n'
        for family, name in FONTS.items()
    )
    tokens = (HERE / "tokens.css").read_text(encoding="utf-8")
    parts = [
        '<div class="panel"></div>',
        f'<div class="title" data-id="title">{esc(spec["title"])}</div>',
    ]
    if spec.get("stats"):
        stats = "".join(render_stat(item, spec) for item in spec["stats"])
        parts.append(f'<div class="stats" data-id="stats">{stats}</div>')
    for group in groups:
        left = MARGIN + group["col"] * (COL_W + GAP)
        vs = f'<span class="vs">{esc(group["vs"])}</span>' if group.get("vs") else ""
        parts.append(
            f'<div class="head" data-id="group {esc(group["name"])}" '
            f'style="left:{left:.1f}px; top:{head_top}px">'
            f"{esc(group['name'])}{vs}</div>"
        )
    for index, card in enumerate(spec["cards"]):
        parts.append(render_card(card, index, top, spec, scales))
    if spec.get("legend"):
        parts.append(render_legend(spec["legend"], top))
    body = "\n".join(parts)
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        f"<style>{faces}{tokens}</style></head><body>{body}"
        f'<pre id="layout-report"></pre><script>{LAYOUT_CHECK}</script></body></html>'
    )


def find_browser(explicit: str | None) -> str:
    for candidate in (explicit, os.environ.get("RELEASE_IMAGES_BROWSER"), *BROWSER_CANDIDATES):
        if candidate and Path(candidate).is_file():
            return candidate
    for name in ("msedge", "chrome", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit("No Edge or Chrome found; pass --browser or set RELEASE_IMAGES_BROWSER")


def run_browser(browser: str, *args: str) -> str:
    base = (
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--window-size={WIDTH},{HEIGHT}",
    )
    result = subprocess.run(
        [browser, *base, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"browser failed ({result.returncode}): {result.stderr.strip()[-500:]}")
    return result.stdout


def layout_issues(browser: str, page: str) -> list[str]:
    dom = run_browser(browser, "--virtual-time-budget=5000", "--dump-dom", page)
    match = re.search(r'<pre id="layout-report">(.*?)</pre>', dom, re.S)
    if match is None or not match.group(1).strip():
        return ["layout check did not finish"]
    return json.loads(html.unescape(match.group(1)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a release-note image from a JSON spec.")
    parser.add_argument("spec", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="PNG path (default: spec path with .png)")
    parser.add_argument("--browser", help="Edge or Chrome executable")
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    output = (args.output or args.spec.with_suffix(".png")).resolve()
    page_path = output.with_suffix(".html")
    try:
        page_path.write_text(build_html(spec), encoding="utf-8")
    except SpecError as error:
        print(f"spec error: {error}", file=sys.stderr)
        return 2
    browser = find_browser(args.browser)
    page = page_path.as_uri()
    run_browser(
        browser,
        f"--force-device-scale-factor={SCALE}",
        "--default-background-color=00000000",
        "--virtual-time-budget=5000",
        f"--screenshot={output}",
        page,
    )
    issues = layout_issues(browser, page)
    print(f"{output} ({WIDTH * SCALE}x{HEIGHT * SCALE})")
    for issue in issues:
        print(f"layout: {issue}", file=sys.stderr)
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
