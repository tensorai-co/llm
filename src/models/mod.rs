//! One folder for each model, with everything that is special about it. The
//! folder has the name that `config.json` gives as `model_type`.

use std::path::Path;

use nn::{DType, Device};

use crate::{
    Decoder, Error, Result,
    chat::OpenFormat,
    config::Settings,
    weights::{Names, Weights},
};

mod afmoe;
mod apertus;
mod arcee;
mod bailing_hybrid;
mod bailing_moe;
mod bienenelfe1;
mod bitnet;
mod deepseek_v3;
mod dory;
mod ernie4_5;
mod exaone;
mod exaone4;
mod falcon_h1;
mod flex_olmo;
mod gemma4;
mod gemma4_unified;
mod glm4;
mod gpt_oss;
mod granite;
mod granite_swa;
mod granitemoe_swa;
mod granitemoehybrid;
mod hunyuan_v1_dense;
mod hyperclovax;
mod internlm3;
mod jamba;
mod lfm2;
mod lfm2_moe;
mod lfm3;
mod llama;
mod mellum;
mod minicpm5_moe;
mod ministral3;
mod mistral;
mod mixtral;
mod nemotron_h;
mod olmo2;
mod olmo3;
mod olmo_hybrid;
mod olmoe;
mod phi3;
mod phimoe;
mod qwen2;
mod qwen3;
mod qwen3_5;
mod qwen3_5_moe;
mod qwen3_moe;
mod qwen3_next;
mod smollm3;
mod youtu;
mod zaya;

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
    /// What its GGUF files look like, if `llm` can read them
    gguf: Option<Names>,
    /// How it writes its answers
    pub(crate) format: OpenFormat,
}

/// All kinds of models that `llm` can open.
pub const MODELS: &[ModelKind] = &[
    afmoe::MODEL,
    apertus::MODEL,
    arcee::MODEL,
    bailing_hybrid::MODEL,
    bailing_moe::MODEL,
    bienenelfe1::MODEL,
    bitnet::MODEL,
    deepseek_v3::MODEL,
    ernie4_5::MODEL,
    dory::MODEL,
    exaone4::MODEL,
    exaone::MODEL,
    falcon_h1::MODEL,
    flex_olmo::MODEL,
    gemma4::MODEL,
    gemma4_unified::MODEL,
    glm4::MODEL,
    gpt_oss::MODEL,
    granite::MODEL,
    granite_swa::MODEL,
    granitemoe_swa::MODEL,
    granitemoehybrid::MODEL,
    hunyuan_v1_dense::MODEL,
    hyperclovax::MODEL,
    internlm3::MODEL,
    jamba::MODEL,
    lfm2::MODEL,
    lfm2_moe::MODEL,
    lfm3::MODEL,
    llama::MODEL,
    mellum::MODEL,
    minicpm5_moe::MODEL,
    ministral3::MODEL,
    mistral::MODEL,
    mixtral::MODEL,
    nemotron_h::MODEL,
    olmo2::MODEL,
    olmo3::MODEL,
    olmo_hybrid::MODEL,
    olmoe::MODEL,
    phi3::MODEL,
    phimoe::MODEL,
    qwen2::MODEL,
    qwen3::MODEL,
    qwen3_5::MODEL,
    qwen3_5_moe::MODEL,
    qwen3_moe::MODEL,
    qwen3_next::MODEL,
    smollm3::MODEL,
    youtu::MODEL,
    zaya::MODEL,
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

/// Opens a model with the weights from its folder, or from a GGUF file.
pub(crate) fn open(
    folder: &Path,
    file: Option<&Path>,
    dtype: DType,
    device: &Device,
) -> Result<Decoder> {
    let mut settings = Settings::open(folder)?.text()?;
    let model = find(&mut settings)?;
    // This is about the weights in the folder.
    let compact = settings.compact()?;
    let weights = match (file, &model.gguf) {
        (None, _) => Weights::open(folder, dtype, compact, device)?,
        (Some(file), Some(names)) => Weights::open_gguf(file, names, dtype, device)?,
        (Some(_), None) => {
            let kind = model.model_type;
            let message = format!("GGUF files for models of the type `{kind}` are not supported");
            return Err(Error::Weight(message));
        }
    };
    let decoder = (model.build)(settings, &weights)?;
    weights.finish()?;
    Ok(decoder)
}
