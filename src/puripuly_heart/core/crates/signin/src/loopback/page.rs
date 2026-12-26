include!(concat!(env!("OUT_DIR"), "/texts.rs"));

const PAGE: &str = include_str!("page.html");

pub(super) fn render(locale: &str) -> String {
    let base = locale.split('-').next().unwrap_or_default();
    let (locale, [title, lines @ ..]) = [locale, base]
        .into_iter()
        .find_map(|wanted| TEXTS.iter().find(|(known, _)| *known == wanted))
        .unwrap_or(&TEXTS[0]);
    let font = match *locale {
        "ko" => r#""NanumSquareRound", system-ui, sans-serif"#,
        "ja" => r#""M PLUS Rounded 1c", system-ui, sans-serif"#,
        "zh-CN" => r#""ResourceHanRoundedCN", system-ui, sans-serif"#,
        _ => "system-ui, sans-serif",
    };
    PAGE.replace("\r\n", "\n")
        .replace("{locale}", locale)
        .replace("{title}", title)
        .replace("{font}", font)
        .replace("{lines}", &lines.join("<br>\n"))
}
