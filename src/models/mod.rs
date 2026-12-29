//! One folder for each model, with everything that is special about it. The
//! folder has the name that `config.json` gives as `model_type`.

use std::path::Path;

use nn::{DType, Device};

use crate::{Decoder, Error, Result, config::Settings, weights::Weights};

mod gpt_oss;
mod llama;
mod qwen3;
mod qwen3_moe;

type Build = fn(Settings, &Weights) -> Result<Decoder>;

/// A kind of model that [`Decoder`] can open.
#[derive(Debug)]
#[non_exhaustive]
pub struct Model {
    /// The name in `config.json`
    pub model_type: &'static str,
    /// The published models that were compared with Transformers, in the exact
    /// version. Others of the same type should work, too.
    pub compared: &'static [&'static str],
    build: Build,
}

/// All kinds of models that [`Decoder`] can open.
pub const MODELS: &[Model] = &[
    Model {
        model_type: "gpt_oss",
        compared: &[
            "https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee",
        ],
        build: gpt_oss::build,
    },
    Model {
        model_type: "llama",
        compared: &[
            "https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/tree/6a6f4aa4197940add57724a7707d069478df56b1",
            "https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674",
        ],
        build: llama::build,
    },
    Model {
        model_type: "qwen3",
        compared: &[
            "https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca",
        ],
        build: qwen3::build,
    },
    Model {
        model_type: "qwen3_moe",
        compared: &[
            "https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/tree/d206ba732169f29bb77fbf80fc2c4b81d4d30782",
        ],
        build: qwen3_moe::build,
    },
];

pub(crate) fn open(folder: &Path, dtype: DType, device: &Device) -> Result<Decoder> {
    let mut settings = Settings::open(folder)?;
    let name: String = settings.required("model_type")?;
    let Some(model) = MODELS.iter().find(|model| model.model_type == name) else {
        let known: Vec<_> = MODELS.iter().map(|model| model.model_type).collect();
        let known = known.join(", ");
        return Err(Error::Config(format!(
            "models of the type `{name}` are not supported, only {known}"
        )));
    };
    let weights = Weights::open(folder, dtype, settings.fp8()?, device)?;
    let decoder = (model.build)(settings, &weights)?;
    weights.finish()?;
    Ok(decoder)
}
