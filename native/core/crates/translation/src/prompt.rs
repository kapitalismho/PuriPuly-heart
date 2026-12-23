use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::LazyLock;

use puripuly_base::{Channel, Failure, FailureCategory};

use crate::language;
use crate::text::strip;
use crate::translator::Kind;

const DIRECTORY_VARIABLE: &str = "PURIPULY_HEART_PROMPTS_DIR";
const UNSPECIFIED: &str = "<input>";
const FALLBACK_EXAMPLES: &str = "fallback";
const NEIGHBOURS_INSTRUCTION: &str = "Current peer turn is reference only. Translate only <input>, \
    returning only the translation of that segment.";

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
    provisional: Option<String>,
    continuation: Option<String>,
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

pub(crate) struct Asked<'a> {
    pub channel: Channel,
    pub kind: Kind,
    pub neighbours: bool,
    pub source: &'a str,
    pub target: &'a str,
}

pub(crate) fn render(custom: Option<&str>, luna: bool, asked: &Asked) -> Result<String, Failure> {
    let prompts = prompts()?;
    let template = match custom.filter(|prompt| !strip(prompt).is_empty()) {
        Some(prompt) => prompt,
        None if luna => prompts
            .luna
            .as_deref()
            .ok_or_else(|| unreadable("translation_prompt_luna"))?,
        None => &prompts.template,
    };
    prompts.render(template, asked)
}

pub(crate) fn fill_languages(
    prompt: String,
    target_suffices: bool,
    source: &str,
    target: &str,
) -> Result<String, Failure> {
    let asked = prompt.contains("{source_language}")
        || target_suffices && prompt.contains("{target_language}");
    if !asked {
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
        let mut templates = bundled!(
            "": "translation_prompt", "translation_prompt_luna",
            "peer_provisional_instruction", "peer_continuation_instruction",
        );
        Self {
            template: templates.remove("translation_prompt").unwrap_or_default(),
            luna: templates.remove("translation_prompt_luna"),
            provisional: templates.remove("peer_provisional_instruction"),
            continuation: templates.remove("peer_continuation_instruction"),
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
            provisional: file("peer_provisional_instruction.md").ok(),
            continuation: file("peer_continuation_instruction.md").ok(),
            target_rules: folder("prompt-rules/target-language"),
            pair_examples: folder("prompt-examples/language-pair"),
            external: true,
        })
    }

    fn render(&self, template: &str, asked: &Asked) -> Result<String, Failure> {
        let Asked {
            channel,
            source,
            target,
            ..
        } = *asked;
        let peer = channel == Channel::Peer;
        let provisional = peer && asked.kind == Kind::Preview;
        let continuation = peer && asked.kind == Kind::Continuation;
        let instruction =
            |wanted: bool, section: &str, name: &str, text: &Option<String>| match text
                .as_deref()
                .filter(|text| !text.is_empty())
            {
                Some(text) if wanted => Ok(Cow::Owned(format!("\n\n{text}"))),
                None if wanted && template.contains(&format!("${{{section}}}")) => {
                    Err(unreadable(name))
                }
                _ => Ok(Cow::Borrowed("")),
            };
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
            (
                "peerContinuationSection",
                instruction(
                    continuation,
                    "peerContinuationSection",
                    "peer_continuation_instruction",
                    &self.continuation,
                )?,
            ),
            (
                "peerProvisionalSection",
                instruction(
                    provisional,
                    "peerProvisionalSection",
                    "peer_provisional_instruction",
                    &self.provisional,
                )?,
            ),
            (
                "sourceLanguageSetting",
                source_name.unwrap_or("Unspecified").into(),
            ),
            ("endCompleteSourceOnly", Cow::Borrowed("")),
            ("targetLanguageRules", rules.into()),
            ("translationExamples", examples.as_str().into()),
            (
                "completeSourceOnly",
                Cow::Borrowed(if provisional || continuation {
                    ""
                } else {
                    "true"
                }),
            ),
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
        if peer && asked.neighbours {
            rendered.truncate(rendered.trim_end().len());
            rendered.push_str("\n\n");
            rendered.push_str(NEIGHBOURS_INSTRUCTION);
        }
        Ok(rendered)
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
