//! PLaMo 2 from Preferred Networks. Every second layer is a state space model.

mod config;
mod mamba;

use nn::Device;

use self::{config::Config, mamba::Mamba};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::{Norm, Settings, Sizes},
    decoder::{Common, Layer, Mixer, NormNames},
    layers::{Attention, Gated},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "plamo2",
    compared: &[
        "https://huggingface.co/pfnet/plamo-2.1-2b-cpt/tree/07d01cbc359dc2748ac3fd56eb55efd9ef7f3a00",
        "https://huggingface.co/pfnet/plamo-2-1b/tree/92c75fd6eea9018bcb9c33ee8921589febe071fa",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

const NORMS: [NormNames; 2] = [
    NormNames {
        before: Some("pre_mixer_norm"),
        after: Some("post_mixer_norm"),
    },
    NormNames {
        before: Some("pre_mlp_norm"),
        after: Some("post_mlp_norm"),
    },
];

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let device: &Device = weights.device();
    let config = Config::read(settings, device)?;
    weights.rename(RENAMED);
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, name| {
        let mixer = format!("{name}.self_attn");
        let mixer: Box<dyn Mixer> = match &config.attention[index] {
            Some(attention) => Box::new(Attention::open(weights, &mixer, attention.clone())?),
            None => Box::new(Mamba::open(weights, &mixer, config.mamba)?),
        };
        layer(weights, name, sizes, config.inner, mixer)
    })
}

/// Parts of the names here and in the files
pub(super) const RENAMED: &[(&str, &str)] = &[
    ("model.layers.", "model.layers.layers."),
    (".self_attn.", ".mixer."),
];

/// A layer with the same feed-forward part and norms as in all versions.
pub(super) fn layer(
    weights: &Weights,
    name: &str,
    sizes: &Sizes,
    inner: usize,
    mixer: Box<dyn Mixer>,
) -> Result<Box<dyn Layer>> {
    let names = ["gate_up_proj", "down_proj"].map(|part| format!("{name}.mlp.{part}"));
    let names = [names[0].as_str(), &names[1]];
    let gated = Gated::open_joined(weights, names, sizes.hidden, inner)?;
    // They found that the model gets worse if all of these are 1.
    let after = [1.0 / 5.0, 5_f32.powf(-1.5)].map(|offset| Norm {
        offset,
        ..sizes.norm
    });
    let parts = (mixer, Box::new(gated) as _);
    Ok(Box::new(Common::open_with(
        weights,
        name,
        sizes,
        &NORMS,
        [sizes.norm, after[0], after[1]],
        parts,
    )?))
}
