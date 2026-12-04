from __future__ import annotations

from pathlib import Path

import pytest

import puripuly_heart.config.prompts as prompts_module
from puripuly_heart.config.prompts import (
    build_translation_prompt_variables,
    get_default_prompt,
    get_prompts_dir,
    get_translation_prompt_template,
    list_prompts,
    load_prompt_for_provider,
    normalize_system_prompt_override,
    render_translation_prompt_template,
    resolve_system_prompt,
    warm_prompt_cache,
)


def test_load_prompt_for_llm_providers_uses_shared_translation_prompt() -> None:
    raw = (get_prompts_dir() / "translation_prompt.md").read_text(encoding="utf-8").strip()
    assert load_prompt_for_provider("index_translate") == raw
    assert load_prompt_for_provider("qwen") == raw
    assert load_prompt_for_provider("deepseek") == raw
    assert load_prompt_for_provider("openrouter") == raw
    assert load_prompt_for_provider("local_llm") == raw


def test_default_prompt_override_follows_packaged_prompt_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    template = prompts_dir / "translation_prompt.md"
    monkeypatch.setenv("PURIPULY_HEART_PROMPTS_DIR", str(prompts_dir))

    template.write_text("FIRST DEFAULT", encoding="utf-8")
    prompts_module._reset_prompt_cache_for_tests()
    assert resolve_system_prompt(None) == "FIRST DEFAULT"
    assert normalize_system_prompt_override("FIRST DEFAULT") is None

    template.write_text("SECOND DEFAULT", encoding="utf-8")
    prompts_module._reset_prompt_cache_for_tests()
    assert resolve_system_prompt(None) == "SECOND DEFAULT"
    assert resolve_system_prompt("CUSTOM") == "CUSTOM"
    assert normalize_system_prompt_override("CUSTOM") == "CUSTOM"


@pytest.mark.parametrize("model", [None, "gpt-6-luna"])
@pytest.mark.parametrize("source", ["Korean", "French"])
def test_stock_translation_prompt_uses_target_rules_without_examples(
    model: str | None, source: str
) -> None:
    template = get_translation_prompt_template(model=model)

    rendered = render_translation_prompt_template(
        template,
        source_name=source,
        target_name="English",
    )

    assert f"Source: {source}\nTarget: English\nChannel: self" in rendered
    assert "Use contractions" in rendered
    assert "### Target language Rules" in rendered
    assert "## Examples" not in rendered
    assert "\n\n\n" not in rendered
    assert "${" not in rendered


def test_custom_prompt_uses_target_english_fallback_examples() -> None:
    template = "Translate ${sourceName} to ${targetName}.\n${translationExamplesSection}"

    rendered = render_translation_prompt_template(
        template,
        source_name="French",
        target_name="English",
    )

    assert "J'ai trouvé un nouvel avatar." in rendered
    assert "I'm gonna go make some coffee." in rendered


def test_chinese_traditional_example_selection_does_not_reuse_simplified_examples() -> None:
    template = "${translationExamplesSection}"

    english_rendered = render_translation_prompt_template(
        template,
        source_name="Chinese Traditional",
        target_name="English",
    )
    korean_variables = build_translation_prompt_variables(
        "Chinese Traditional",
        "Korean",
    )

    assert "J'ai trouvé un nouvel avatar." in english_rendered
    assert "刚才在那边弹吉他的那个人挺厉害的" not in english_rendered
    assert korean_variables["translationExamples"] == ""
    assert korean_variables["translationExamplesSection"] == ""


def test_custom_prompt_directory_keeps_its_pair_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "translation_prompt.md").write_text(
        "For ${inputChannel}: ${translationExamples}", encoding="utf-8"
    )
    examples_dir = tmp_path / "prompt-examples" / "language-pair"
    examples_dir.mkdir(parents=True)
    (examples_dir / "english-to-japanese.md").write_text(
        "Sample for ${inputChannel}", encoding="utf-8"
    )
    monkeypatch.setenv("PURIPULY_HEART_PROMPTS_DIR", str(tmp_path))

    assert (
        render_translation_prompt_template(
            get_translation_prompt_template(),
            source_name="English",
            target_name="Japanese",
            input_channel="peer",
        )
        == "For peer: Sample for peer"
    )


def test_chinese_target_variants_use_shared_chinese_rules() -> None:
    variables = build_translation_prompt_variables(
        "English",
        "Chinese Traditional (Taiwan)",
    )

    assert 'Default to "你"' in variables["targetLanguageRules"]
    assert "Prefer natural softeners" in variables["targetLanguageRules"]


def test_target_rule_file_applies_without_loader_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "translation_prompt.md").write_text(
        "${targetLanguageRulesSection}", encoding="utf-8"
    )
    rules_dir = tmp_path / "prompt-rules" / "target-language"
    rules_dir.mkdir(parents=True)
    (rules_dir / "spanish.md").write_text("* Spanish rule.", encoding="utf-8")
    monkeypatch.setenv("PURIPULY_HEART_PROMPTS_DIR", str(tmp_path))

    spanish = build_translation_prompt_variables("English", "Spanish")
    french = build_translation_prompt_variables("English", "French")

    assert spanish["targetLanguageRulesSection"] == "### Target language Rules\n* Spanish rule.\n\n"
    assert french["targetLanguageRulesSection"] == ""


def test_warm_prompt_cache_prevents_request_time_file_reads(monkeypatch) -> None:
    warm_prompt_cache()

    def fail_read(_path: Path) -> str:
        raise AssertionError("prompt files should not be read after warm_prompt_cache()")

    monkeypatch.setattr(prompts_module, "_read_prompt_text", fail_read)

    rendered = render_translation_prompt_template(
        get_translation_prompt_template(),
        source_name="Japanese",
        target_name="Korean",
    )

    assert "Japanese" in rendered
    assert "Korean" in rendered
    assert "해요체" in rendered


def test_unspecified_source_uses_input_ref_and_skips_pair_examples() -> None:
    variables = build_translation_prompt_variables(
        "English",
        "Japanese",
        source_specified=False,
    )
    rendered = render_translation_prompt_template(
        get_translation_prompt_template(),
        source_name="English",
        target_name="Japanese",
        source_specified=False,
    )

    assert variables["sourceName"] == "<input>"
    assert variables["sourceTextRef"] == "<input>"
    assert variables["translationExamples"] == ""
    assert variables["translationExamplesSection"] == ""
    assert variables["targetLanguageRulesSection"].startswith("### Target language Rules\n")
    assert "Source: Unspecified\nTarget: Japanese" in rendered
    assert "## Examples" not in rendered
    assert "### Target language Rules" in rendered
    assert "\n\n\n" not in rendered


def test_unspecified_source_to_english_skips_fallback_examples() -> None:
    variables = build_translation_prompt_variables(
        "French",
        "English",
        source_specified=False,
    )
    rendered = render_translation_prompt_template(
        "Translate ${sourceTextRef} to ${targetName}.\n${translationExamplesSection}",
        source_name="French",
        target_name="English",
        source_specified=False,
    )

    assert variables["translationExamples"] == ""
    assert variables["translationExamplesSection"] == ""
    assert rendered.startswith("Translate <input> to English.")
    assert "## Examples" not in rendered


def test_missing_rules_and_examples_omit_optional_section_headings() -> None:
    rendered = render_translation_prompt_template(
        get_translation_prompt_template(),
        source_name="English",
        target_name="French",
    )

    assert "### Target language Rules" not in rendered
    assert "## Examples" not in rendered
    assert "\n\n\n" not in rendered


def test_build_translation_prompt_variables_returns_expected_keys_and_content() -> None:
    variables = build_translation_prompt_variables("English", "Japanese")

    assert set(variables) == {
        "sourceName",
        "sourceTextRef",
        "sourceLanguageSetting",
        "targetName",
        "inputChannel",
        "targetLanguageRules",
        "targetLanguageRulesSection",
        "translationExamples",
        "translationExamplesSection",
        "completeSourceOnly",
        "endCompleteSourceOnly",
        "peerProvisionalSection",
        "peerContinuationSection",
    }
    assert variables["sourceName"] == "English"
    assert variables["sourceTextRef"] == "the English text"
    assert variables["targetName"] == "Japanese"
    assert variables["inputChannel"] == "self"
    assert "タメ口" in variables["targetLanguageRules"]
    assert variables["targetLanguageRulesSection"].startswith("### Target language Rules\n")
    assert "Context Use Example" in variables["translationExamples"]
    assert variables["translationExamplesSection"].startswith("## Examples\n")


def test_get_prompts_dir_prefers_env(tmp_path, monkeypatch) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "default.txt").write_text("DEFAULT", encoding="utf-8")

    monkeypatch.setenv("PURIPULY_HEART_PROMPTS_DIR", str(prompts_dir))

    assert get_prompts_dir() == prompts_dir


def test_list_prompts_returns_sorted_names(tmp_path, monkeypatch) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "b.md").write_text("B", encoding="utf-8")
    (prompts_dir / "a.md").write_text("A", encoding="utf-8")

    monkeypatch.setenv("PURIPULY_HEART_PROMPTS_DIR", str(prompts_dir))

    assert list_prompts() == ["a", "b"]


def test_load_prompt_for_provider_requires_translation_prompt_for_llm_provider(
    tmp_path, monkeypatch
) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "default.txt").write_text("DEFAULT", encoding="utf-8")

    monkeypatch.setenv("PURIPULY_HEART_PROMPTS_DIR", str(prompts_dir))

    with pytest.raises(FileNotFoundError):
        load_prompt_for_provider("openrouter")


def test_list_prompts_returns_empty_when_missing(monkeypatch, tmp_path) -> None:
    missing_dir = tmp_path / "missing"
    monkeypatch.setattr(prompts_module, "get_prompts_dir", lambda: missing_dir)

    assert list_prompts() == []


def test_get_default_prompt_reads_translation_prompt(tmp_path, monkeypatch) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "translation_prompt.md").write_text("TRANSLATION", encoding="utf-8")

    monkeypatch.setenv("PURIPULY_HEART_PROMPTS_DIR", str(prompts_dir))

    assert get_default_prompt() == "TRANSLATION"


def test_get_prompts_dir_is_independent_of_cwd(tmp_path, monkeypatch) -> None:
    expected = get_prompts_dir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PURIPULY_HEART_PROMPTS_DIR", raising=False)

    assert get_prompts_dir() == expected


def test_native_prompt_resources_never_fall_back_to_retired_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retired = tmp_path / "prompts"
    retired.mkdir()
    (retired / "translation_prompt.md").write_text("RETIRED ROOT", encoding="utf-8")
    monkeypatch.delenv("PURIPULY_HEART_PROMPTS_DIR", raising=False)
    monkeypatch.setenv("PURIPULY_HEART_NATIVE_RESOURCE_ROOT", str(tmp_path))

    assert get_prompts_dir() == tmp_path / "puripuly_heart" / "data" / "prompts"
    with pytest.raises(FileNotFoundError, match="Required translation prompt not found"):
        get_translation_prompt_template()
