//! One folder for each model, with everything that is special about it. The
//! folder has the name that `config.json` gives as `model_type`.

use std::path::Path;

use nn::{DType, Device};

use crate::{Decoder, Error, Result, config::Settings, weights::Weights};

mod qwen3;

type Build = fn(Settings, &Weights) -> Result<Decoder>;

const MODELS: &[(&str, Build)] = &[("qwen3", qwen3::build)];

pub(crate) fn open(folder: &Path, dtype: DType, device: &Device) -> Result<Decoder> {
    let mut settings = Settings::open(folder)?;
    let name: String = settings.required("model_type")?;
    let Some((_, build)) = MODELS.iter().find(|(known, _)| *known == name) else {
        let known: Vec<_> = MODELS.iter().map(|(known, _)| *known).collect();
        let known = known.join(", ");
        return Err(Error::Config(format!(
            "models of the type `{name}` are not supported, only {known}"
        )));
    };
    let weights = Weights::open(folder, dtype, device)?;
    let decoder = build(settings, &weights)?;
    weights.finish()?;
    Ok(decoder)
}
