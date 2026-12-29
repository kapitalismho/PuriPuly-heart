use crate::evidence::{ModelAsset, ModelPurpose};
use puripuly_base::tinyasr::{self, Pack};
use puripuly_messages::Message;
use puripuly_messages::text::Value;

pub const COHERE_NANO: &str = "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu";
pub const GIGAAM: &str = "gigaam-v4-e2e-rnnt-q8-0-transcribe-cpu";
pub const FUN_ASR_NANO: &str = "fun-asr-nano-2512-q8-0-transcribe-cpu";
pub const KANARIA: &str = "kanaria-v1.0-ja-q8";
pub const QWEN_GPU: &str = "qwen3-asr-1.7b-q6-k-transcribe-vulkan";
pub const COHERE_GPU: &str = "cohere-transcribe-2.0-q6-k-transcribe-vulkan";
pub const GEMMA_E4B: &str = "gemma-4-e4b-it-qat-ud-q4-k-xl";
pub const GEMMA_26B: &str = "gemma-4-26b-a4b-it-qat-ud-q4-k-xl";

pub fn local_models() -> impl Iterator<Item = ModelAsset> {
    [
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
    ]
    .into_iter()
    .chain(Pack::ALL.iter().map(|pack| {
        let info = pack.info();
        ModelAsset {
            id: info.id,
            name: info.name,
            description: "tinyasr",
            purpose: ModelPurpose::Recognition,
            size_bytes: info.bytes,
            importable: true,
            required_files: std::slice::from_ref(&info.file),
        }
    }))
}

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

pub fn tinyasr_model_for_language(language: &str) -> Option<&'static str> {
    tinyasr::resolve(language).map(|(pack, _)| pack.info().id)
}

pub(crate) fn display_name(id: &str) -> Value {
    let label = format!("local_stt.model.{id}");
    if crate::text::known(&label) {
        return Message::new(label).into();
    }
    local_models()
        .find(|model| model.id == id)
        .map_or(id, |model| model.name)
        .into()
}
