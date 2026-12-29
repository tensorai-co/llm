//! One folder for each model, with everything that is special about it. The
//! folder has the name that `config.json` gives as `model_type`.

use std::path::Path;

use nn::{DType, Device};

use crate::{Decoder, Error, Result, chat::OpenFormat, config::Settings, weights::Weights};

mod deepseek_v3;
mod falcon_h1;
mod flex_olmo;
mod gemma4;
mod gemma4_unified;
mod gpt_oss;
mod granite;
mod granite_swa;
mod granitemoe_swa;
mod granitemoehybrid;
mod lfm2;
mod lfm2_moe;
mod lfm3;
mod llama;
mod ministral3;
mod mistral;
mod nemotron_h;
mod olmo2;
mod olmo3;
mod olmo_hybrid;
mod olmoe;
mod qwen2;
mod qwen3;
mod qwen3_5;
mod qwen3_5_moe;
mod qwen3_moe;
mod qwen3_next;

type Build = fn(Settings, &Weights) -> Result<Decoder>;

/// A kind of model that `llm` can open.
#[derive(Debug)]
#[non_exhaustive]
pub struct ModelKind {
    /// The name in `config.json`
    pub model_type: &'static str,
    /// The published models that were compared with Transformers, in the exact
    /// version. Others of the same type should work, too.
    pub compared: &'static [&'static str],
    build: Build,
    /// How it writes its answers
    pub(crate) format: OpenFormat,
}

/// All kinds of models that `llm` can open.
pub const MODELS: &[ModelKind] = &[
    deepseek_v3::MODEL,
    falcon_h1::MODEL,
    flex_olmo::MODEL,
    gemma4::MODEL,
    gemma4_unified::MODEL,
    gpt_oss::MODEL,
    granite::MODEL,
    granite_swa::MODEL,
    granitemoe_swa::MODEL,
    granitemoehybrid::MODEL,
    lfm2::MODEL,
    lfm2_moe::MODEL,
    lfm3::MODEL,
    llama::MODEL,
    ministral3::MODEL,
    mistral::MODEL,
    nemotron_h::MODEL,
    olmo2::MODEL,
    olmo3::MODEL,
    olmo_hybrid::MODEL,
    olmoe::MODEL,
    qwen2::MODEL,
    qwen3::MODEL,
    qwen3_5::MODEL,
    qwen3_5_moe::MODEL,
    qwen3_moe::MODEL,
    qwen3_next::MODEL,
];

/// Finds the code for a model.
fn find(settings: &mut Settings) -> Result<&'static ModelKind> {
    let name: String = settings.required("model_type")?;
    let name = name.strip_suffix("_text").unwrap_or(&name);
    let model = MODELS.iter().find(|model| model.model_type == name);
    model.ok_or_else(|| {
        let known: Vec<_> = MODELS.iter().map(|model| model.model_type).collect();
        let known = known.join(", ");
        Error::Config(format!(
            "models of the type `{name}` are not supported, only {known}"
        ))
    })
}

pub(crate) fn kind(folder: &Path) -> Result<&'static ModelKind> {
    find(&mut Settings::open(folder)?.text()?)
}

pub(crate) fn open(folder: &Path, dtype: DType, device: &Device) -> Result<Decoder> {
    let mut settings = Settings::open(folder)?.text()?;
    let model = find(&mut settings)?;
    let weights = Weights::open(folder, dtype, settings.fp8()?, device)?;
    let decoder = (model.build)(settings, &weights)?;
    weights.finish()?;
    Ok(decoder)
}

/// Gets a model from Hugging Face. The weights come last, after it is clear that
/// there is code for them.
#[cfg(feature = "hf")]
pub(crate) fn fetch(name: &str, options: &hf::Options) -> Result<std::path::PathBuf> {
    let config = options.config(&compared(name.parse()?)?)?;
    find(&mut Settings::open(&config.folder)?.text()?)?;
    Ok(options.fetch(&config.name)?)
}

/// Takes the version from the list if the name has none.
#[cfg(feature = "hf")]
fn compared(name: hf::Name) -> Result<hf::Name> {
    if name.version().is_some() {
        return Ok(name);
    }
    for address in MODELS.iter().flat_map(|model| model.compared) {
        let known: hf::Name = address.parse()?;
        // Hugging Face does not care about upper and lower case.
        if known.publisher().eq_ignore_ascii_case(name.publisher())
            && known.model().eq_ignore_ascii_case(name.model())
        {
            return Ok(known);
        }
    }
    Ok(name)
}
