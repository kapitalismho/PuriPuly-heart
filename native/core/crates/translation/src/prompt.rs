use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::LazyLock;

use puripuly_base::{Channel, Failure, FailureCategory};

use crate::language;
use crate::text::strip;

const DIRECTORY_VARIABLE: &str = "PURIPULY_HEART_PROMPTS_DIR";
const UNSPECIFIED: &str = "<input>";
const FALLBACK_EXAMPLES: &str = "fallback";

macro_rules! bundled {
    ($directory:literal: $($name:literal),+ $(,)?) => {
        BTreeMap::from([$((
            $name.to_owned(),
            clean(include_str!(concat!(
                "../../../../../src/puripuly_heart/data/prompts/", $directory, $name, ".md"
            ))),
        )),+])
    };
}

struct Prompts {
    template: String,
    luna: Option<String>,
    target_rules: BTreeMap<String, String>,
    pair_examples: BTreeMap<String, String>,
    external: bool,
}

static PROMPTS: LazyLock<Result<Prompts, Failure>> = LazyLock::new(|| {
    match std::env::var_os(DIRECTORY_VARIABLE).filter(|directory| !directory.is_empty()) {
        Some(directory) => Prompts::read(Path::new(&directory)),
        None => Ok(Prompts::bundled()),
    }
});

fn prompts() -> Result<&'static Prompts, Failure> {
    PROMPTS.as_ref().map_err(Clone::clone)
}

pub(crate) fn render(
    custom: Option<&str>,
    luna: bool,
    channel: Channel,
    source_language: &str,
    target_language: &str,
) -> Result<String, Failure> {
    let prompts = prompts()?;
    let template = match custom.filter(|prompt| !strip(prompt).is_empty()) {
        Some(prompt) => prompt,
        None if luna => prompts
            .luna
            .as_deref()
            .ok_or_else(|| unreadable("translation_prompt_luna"))?,
        None => &prompts.template,
    };
    Ok(prompts.render(template, channel, source_language, target_language))
}

pub(crate) fn fill_languages(
    prompt: String,
    source: &str,
    target: &str,
) -> Result<String, Failure> {
    if !prompt.contains("{source_language}") {
        return Ok(prompt);
    }
    let mut output = String::with_capacity(prompt.len());
    let mut rest = prompt.as_str();
    while let Some(at) = rest.find(['{', '}']) {
        output.push_str(&rest[..at]);
        rest = &rest[at..];
        let (written, length) = [
            ("{{", "{"),
            ("}}", "}"),
            ("{source_language}", source),
            ("{target_language}", target),
        ]
        .into_iter()
        .find_map(|(token, written)| rest.starts_with(token).then_some((written, token.len())))
        .ok_or_else(|| {
            Failure::new(
                "provider.llm",
                "translate",
                "provider.unknown",
                FailureCategory::Unknown,
            )
            .with("provider", "llm")
            .with("reason", "invalid_prompt_placeholder")
        })?;
        output.push_str(written);
        rest = &rest[length..];
    }
    output.push_str(rest);
    Ok(output)
}

fn clean(content: &str) -> String {
    strip(&content.replace("\r\n", "\n")).to_owned()
}

fn unreadable(name: &str) -> Failure {
    Failure::new(
        "translation.prompts",
        "load",
        "prompt_unavailable",
        FailureCategory::Configuration,
    )
    .with("prompt", name)
}

impl Prompts {
    fn bundled() -> Self {
        let mut templates = bundled!("": "translation_prompt", "translation_prompt_luna");
        Self {
            template: templates.remove("translation_prompt").unwrap_or_default(),
            luna: templates.remove("translation_prompt_luna"),
            target_rules: bundled!(
                "prompt-rules/target-language/": "chinese", "english", "japanese", "korean",
            ),
            pair_examples: bundled!(
                "prompt-examples/language-pair/":
                "chinese-simplified-to-english",
                "chinese-simplified-to-japanese",
                "chinese-simplified-to-korean",
                "english-to-chinese-simplified",
                "english-to-japanese",
                "english-to-korean",
                "fallback",
                "japanese-to-chinese-simplified",
                "japanese-to-english",
                "japanese-to-korean",
                "korean-to-chinese-simplified",
                "korean-to-english",
                "korean-to-japanese",
            ),
            external: false,
        }
    }

    fn read(directory: &Path) -> Result<Self, Failure> {
        let file = |name: &str| {
            std::fs::read_to_string(directory.join(name)).map(|content| clean(&content))
        };
        let folder = |name: &str| -> BTreeMap<String, String> {
            let files = std::fs::read_dir(directory.join(name))
                .into_iter()
                .flatten()
                .flatten();
            files
                .map(|entry| entry.path())
                .filter(|path| path.extension().is_some_and(|extension| extension == "md"))
                .filter_map(|path| {
                    let content = std::fs::read_to_string(&path).ok()?;
                    Some((path.file_stem()?.to_str()?.to_owned(), clean(&content)))
                })
                .collect()
        };
        Ok(Self {
            template: file("translation_prompt.md")
                .map_err(|_| unreadable("translation_prompt"))?,
            luna: file("translation_prompt_luna.md").ok(),
            target_rules: folder("prompt-rules/target-language"),
            pair_examples: folder("prompt-examples/language-pair"),
            external: true,
        })
    }

    fn render(&self, template: &str, channel: Channel, source: &str, target: &str) -> String {
        let source_name = (source != "auto").then(|| language::name(source));
        let target_name = language::name(target);
        let target_key = pair_key(target_name);
        let rules_key = if target_key.starts_with("chinese") {
            "chinese"
        } else {
            &target_key
        };
        let rules = self.target_rules.get(rules_key).map_or("", String::as_str);
        let own_template = template != self.template && Some(template) != self.luna.as_deref();
        let examples = source_name
            .filter(|_| self.external || own_template)
            .map(|source| self.examples(&pair_key(source), &target_key))
            .unwrap_or_default()
            .replace("${inputChannel}", channel.as_str());
        let source_text = source_name.map_or(Cow::Borrowed(UNSPECIFIED), |name| {
            format!("the {name} text").into()
        });

        let variables = [
            (
                "targetLanguageRulesSection",
                section("### Target language Rules", rules),
            ),
            (
                "translationExamplesSection",
                section("## Examples", &examples),
            ),
            ("peerContinuationSection", Cow::Borrowed("")),
            ("peerProvisionalSection", Cow::Borrowed("")),
            (
                "sourceLanguageSetting",
                source_name.unwrap_or("Unspecified").into(),
            ),
            ("endCompleteSourceOnly", Cow::Borrowed("")),
            ("targetLanguageRules", rules.into()),
            ("translationExamples", examples.as_str().into()),
            ("completeSourceOnly", Cow::Borrowed("true")),
            ("sourceTextRef", source_text),
            ("inputChannel", channel.as_str().into()),
            ("sourceName", source_name.unwrap_or(UNSPECIFIED).into()),
            ("targetName", target_name.into()),
        ];
        let mut rendered = conditionals(template, &variables);
        for (name, value) in &variables {
            let token = format!("${{{name}}}");
            if rendered.contains(&token) {
                rendered = rendered.replace(&token, value);
            }
        }
        while rendered.contains("\n\n\n") {
            rendered = rendered.replace("\n\n\n", "\n\n");
        }
        rendered
    }

    fn examples(&self, source: &str, target: &str) -> &str {
        let exact = self.pair_examples.get(&format!("{source}-to-{target}"));
        let fallback = || {
            self.pair_examples
                .get(FALLBACK_EXAMPLES)
                .filter(|_| target == "english")
        };
        exact.or_else(fallback).map_or("", String::as_str)
    }
}

fn pair_key(name: &str) -> String {
    match name {
        "Chinese (Simplified)" => "chinese-simplified".to_owned(),
        "Chinese (Traditional)" => "chinese-traditional".to_owned(),
        name => name.to_lowercase(),
    }
}

fn section(heading: &str, body: &str) -> Cow<'static, str> {
    match strip(body) {
        "" => Cow::Borrowed(""),
        body => format!("{heading}\n{body}\n\n").into(),
    }
}

fn conditionals(template: &str, variables: &[(&str, Cow<str>)]) -> String {
    let mut output = String::with_capacity(template.len() + 1024);
    let mut rest = template;
    while let Some(at) = rest.find("${") {
        output.push_str(&rest[..at]);
        rest = &rest[at..];
        let Some((name, body, after)) = conditional(rest) else {
            output.push_str("${");
            rest = &rest[2..];
            continue;
        };
        match variables.iter().find(|(known, _)| *known == name) {
            Some((_, value)) if value.is_empty() => {}
            Some(_) => output.push_str(body),
            None => output.push_str(&rest[..rest.len() - after.len()]),
        }
        rest = after;
    }
    output.push_str(rest);
    output
}

fn conditional(text: &str) -> Option<(&str, &str, &str)> {
    let (name, body) = text.strip_prefix("${")?.split_once('}')?;
    let word = !name.is_empty()
        && name
            .chars()
            .all(|letter| letter.is_alphanumeric() || letter == '_');
    let end = format!("${{end{name}}}");
    let at = word.then(|| {
        body.char_indices().map(|(at, _)| at).find(|&at| {
            body.get(at..at + end.len())
                .is_some_and(|token| token.eq_ignore_ascii_case(&end))
        })
    })??;
    Some((name, &body[..at], &body[at + end.len()..]))
}
