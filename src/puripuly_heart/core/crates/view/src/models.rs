use crate::evidence::{ModelAsset, ModelPurpose};

pub const COHERE_NANO: &str = "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu";
pub const GIGAAM: &str = "gigaam-v4-e2e-rnnt-q8-0-transcribe-cpu";
pub const FUN_ASR_NANO: &str = "fun-asr-nano-2512-q8-0-transcribe-cpu";
pub const KANARIA: &str = "kanaria-v1.0-ja-q8";
pub const QWEN_GPU: &str = "qwen3-asr-1.7b-q6-k-transcribe-vulkan";
pub const COHERE_GPU: &str = "cohere-transcribe-2.0-q6-k-transcribe-vulkan";
pub const GEMMA_E4B: &str = "gemma-4-e4b-it-qat-ud-q4-k-xl";
pub const GEMMA_26B: &str = "gemma-4-26b-a4b-it-qat-ud-q4-k-xl";

pub const TINYASR_ZH: &str = "tinyasr-zh";
pub const TINYASR_EN_ES_IT_PT: &str = "tinyasr-en-es-it-pt";
pub const TINYASR_JA: &str = "tinyasr-ja";
pub const TINYASR_KO: &str = "tinyasr-ko";
pub const TINYASR_FR_DE: &str = "tinyasr-fr-de";
pub const TINYASR_EN_RU_UK: &str = "tinyasr-en-ru-uk";
pub const TINYASR_NL_SV_NO_DA_IS_AF: &str = "tinyasr-nl-sv-no-da-is-af";
pub const TINYASR_PL_CS_SK: &str = "tinyasr-pl-cs-sk";
pub const TINYASR_HU_FI_ET: &str = "tinyasr-hu-fi-et";
pub const TINYASR_ID_MS: &str = "tinyasr-id-ms";
pub const TINYASR_LT_LV: &str = "tinyasr-lt-lv";
pub const TINYASR_AR: &str = "tinyasr-ar";
pub const TINYASR_BG_SR_HR_BS_SL_MK: &str = "tinyasr-bg-sr-hr-bs-sl-mk";
pub const TINYASR_EL: &str = "tinyasr-el";
pub const TINYASR_HI_MR_UR: &str = "tinyasr-hi-mr-ur";
pub const TINYASR_RO_SQ: &str = "tinyasr-ro-sq";
pub const TINYASR_TH_LO: &str = "tinyasr-th-lo";
pub const TINYASR_TR_AZ: &str = "tinyasr-tr-az";
pub const TINYASR_VI: &str = "tinyasr-vi";

pub static LOCAL_MODELS: [ModelAsset; 27] = [
    recognition(
        COHERE_NANO,
        "Cohere Transcribe 2 Nano Q8_0",
        "cohere_nano",
        527_797_280,
    ),
    recognition(GIGAAM, "GigaAM-v4 e2e-RNN-T Q8_0", "gigaam", 255_076_352),
    recognition(
        FUN_ASR_NANO,
        "Fun-ASR-Nano-2512 Q8_0",
        "fun_asr_nano",
        891_271_072,
    ),
    recognition(KANARIA, "Kanaria v1.0 Q8", "kanaria_ja", 287_007_395),
    recognition(QWEN_GPU, "Qwen3 ASR 1.7B Q6_K", "qwen_gpu", 1_692_554_208),
    recognition(
        COHERE_GPU,
        "Cohere Transcribe 2 2B Q6_K",
        "cohere_gpu",
        1_838_045_568,
    ),
    ModelAsset {
        id: GEMMA_E4B,
        name: "Gemma 4 E4B QAT UD Q4 K XL",
        description: "gemma_e4b",
        purpose: ModelPurpose::Translation,
        size_bytes: 4_275_373_792,
        importable: true,
        required_files: &[
            "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
            "mtp-gemma-4-E4B-it.gguf",
        ],
    },
    ModelAsset {
        id: GEMMA_26B,
        name: "Gemma 4 26B A4B QAT UD Q4 K XL",
        description: "gemma_26b",
        purpose: ModelPurpose::Translation,
        size_bytes: 14_249_047_104,
        importable: true,
        required_files: &["gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"],
    },
    tinyasr(
        TINYASR_ZH,
        "TinyASR · 中文 (zh)",
        "tinyasr_zh",
        37_248_428,
        &["zh.tzf.gz"],
    ),
    tinyasr(
        TINYASR_EN_ES_IT_PT,
        "TinyASR · EN / ES / IT / PT",
        "tinyasr_en_es_it_pt",
        32_201_841,
        &["en-es-it-pt.tzf.gz"],
    ),
    tinyasr(
        TINYASR_JA,
        "TinyASR · 日本語 (ja)",
        "tinyasr_ja",
        38_764_152,
        &["ja.tzf.gz"],
    ),
    tinyasr(
        TINYASR_KO,
        "TinyASR · 한국어 (ko)",
        "tinyasr_ko",
        37_771_646,
        &["ko.tzf.gz"],
    ),
    tinyasr(
        TINYASR_FR_DE,
        "TinyASR · FR / DE",
        "tinyasr_fr_de",
        32_274_593,
        &["fr-de.tzf.gz"],
    ),
    tinyasr(
        TINYASR_EN_RU_UK,
        "TinyASR · RU / UK",
        "tinyasr_en_ru_uk",
        33_400_935,
        &["en-ru-uk.tzf.gz"],
    ),
    tinyasr(
        TINYASR_NL_SV_NO_DA_IS_AF,
        "TinyASR · NL / SV / NO / DA",
        "tinyasr_nl_sv_no_da_is_af",
        38_278_216,
        &["nl-sv-no-da-is-af.tzf.gz"],
    ),
    tinyasr(
        TINYASR_PL_CS_SK,
        "TinyASR · PL / CS / SK",
        "tinyasr_pl_cs_sk",
        31_813_763,
        &["pl-cs-sk.tzf.gz"],
    ),
    tinyasr(
        TINYASR_HU_FI_ET,
        "TinyASR · HU / FI / ET",
        "tinyasr_hu_fi_et",
        37_774_766,
        &["hu-fi-et.tzf.gz"],
    ),
    tinyasr(
        TINYASR_ID_MS,
        "TinyASR · ID / MS",
        "tinyasr_id_ms",
        31_307_736,
        &["id-ms.tzf.gz"],
    ),
    tinyasr(
        TINYASR_LT_LV,
        "TinyASR · LT / LV",
        "tinyasr_lt_lv",
        36_807_639,
        &["lt-lv.tzf.gz"],
    ),
    tinyasr(
        TINYASR_AR,
        "TinyASR · AR",
        "tinyasr_ar",
        31_288_180,
        &["ar.tzf.gz"],
    ),
    tinyasr(
        TINYASR_BG_SR_HR_BS_SL_MK,
        "TinyASR · BG",
        "tinyasr_bg_sr_hr_bs_sl_mk",
        36_792_910,
        &["bg-sr-hr-bs-sl-mk.tzf.gz"],
    ),
    tinyasr(
        TINYASR_EL,
        "TinyASR · EL",
        "tinyasr_el",
        35_845_004,
        &["el.tzf.gz"],
    ),
    tinyasr(
        TINYASR_HI_MR_UR,
        "TinyASR · HI",
        "tinyasr_hi_mr_ur",
        31_845_582,
        &["hi-mr-ur.tzf.gz"],
    ),
    tinyasr(
        TINYASR_RO_SQ,
        "TinyASR · RO",
        "tinyasr_ro_sq",
        36_809_390,
        &["ro-sq.tzf.gz"],
    ),
    tinyasr(
        TINYASR_TH_LO,
        "TinyASR · TH",
        "tinyasr_th_lo",
        36_804_870,
        &["th-lo.tzf.gz"],
    ),
    tinyasr(
        TINYASR_TR_AZ,
        "TinyASR · TR",
        "tinyasr_tr_az",
        31_313_496,
        &["tr-az.tzf.gz"],
    ),
    tinyasr(
        TINYASR_VI,
        "TinyASR · VI",
        "tinyasr_vi",
        36_794_068,
        &["vi.tzf.gz"],
    ),
];

const fn recognition(
    id: &'static str,
    name: &'static str,
    description: &'static str,
    size_bytes: u64,
) -> ModelAsset {
    ModelAsset {
        id,
        name,
        description,
        purpose: ModelPurpose::Recognition,
        size_bytes,
        importable: false,
        required_files: &[],
    }
}

const fn tinyasr(
    id: &'static str,
    name: &'static str,
    description: &'static str,
    size_bytes: u64,
    required_files: &'static [&'static str],
) -> ModelAsset {
    ModelAsset {
        id,
        name,
        description,
        purpose: ModelPurpose::Recognition,
        size_bytes,
        importable: true,
        required_files,
    }
}

pub fn tinyasr_model_for_language(language: &str) -> Option<&'static str> {
    let base = language
        .trim()
        .split(['-', '_'])
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    Some(match base.as_str() {
        "zh" => TINYASR_ZH,
        "en" | "es" | "it" | "pt" => TINYASR_EN_ES_IT_PT,
        "ja" => TINYASR_JA,
        "ko" => TINYASR_KO,
        "fr" | "de" => TINYASR_FR_DE,
        "ru" | "uk" => TINYASR_EN_RU_UK,
        "nl" | "sv" | "no" | "da" => TINYASR_NL_SV_NO_DA_IS_AF,
        "pl" | "cs" | "sk" => TINYASR_PL_CS_SK,
        "hu" | "fi" | "et" => TINYASR_HU_FI_ET,
        "id" | "ms" => TINYASR_ID_MS,
        "lt" | "lv" => TINYASR_LT_LV,
        "ar" => TINYASR_AR,
        "bg" => TINYASR_BG_SR_HR_BS_SL_MK,
        "el" => TINYASR_EL,
        "hi" => TINYASR_HI_MR_UR,
        "ro" => TINYASR_RO_SQ,
        "th" => TINYASR_TH_LO,
        "tr" => TINYASR_TR_AZ,
        "vi" => TINYASR_VI,
        _ => return None,
    })
}

pub(crate) fn display_name(id: &str) -> &str {
    LOCAL_MODELS
        .iter()
        .find(|model| model.id == id)
        .map_or(id, |model| model.name)
}
