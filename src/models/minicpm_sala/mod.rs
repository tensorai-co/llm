//! MiniCPM-SALA from OpenBMB. Most layers have linear attention.
//!
//! In texts with more than 8192 tokens, the other layers of OpenBMB's version only look at
//! some blocks of earlier positions, to be faster. Here they always look at all of them.

use super::{ModelKind, minicpm::Config};
use crate::{
    Decoder, Error, Result,
    chat::think,
    config::{Settings, unknown_layer},
    decoder::Mixer,
    layers::{Attention, AttentionConfig, Gated, Gates, Lightning, LightningConfig},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "minicpm_sala",
    compared: &[
        "https://huggingface.co/openbmb/MiniCPM-SALA/tree/9180fe1db74f71fb81bc7105efe88f6b19c959b0",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(mut settings: Settings, weights: &Weights) -> Result<Decoder> {
    let types: Vec<String> = settings.required("mixer_types")?;
    settings.only("attn_use_rope", false)?;
    settings.only("lightning_use_rope", true)?;
    settings.only("lightning_scale", "1/sqrt(d)")?;
    for name in [
        "qk_norm",
        "use_output_gate",
        "use_output_norm",
        "attn_use_output_gate",
    ] {
        settings.only(name, true)?;
    }
    settings.ignore(&["rand_init", "sparse_config"]);
    let heads = settings.size("lightning_nh")?;
    let sizes = [
        settings.size("lightning_nkv")?,
        settings.size("lightning_head_dim")?,
    ];
    let config = Config::read(settings, weights.device())?;
    let (usual, inner) = (config.attention, config.inner);
    if [heads, usual.head_dim] != sizes || types.len() != config.sizes.layers {
        let message = "the settings for `lightning` do not fit the others";
        return Err(Error::Config(message.into()));
    }
    let Some(rope) = usual.rope.clone() else {
        return Err(Error::Config("`rope_theta` is missing".into()));
    };
    let sizes = &config.sizes;
    let linear = LightningConfig {
        hidden: sizes.hidden,
        heads,
        head_dim: sizes.head_dim,
        rope,
        norm: sizes.norm,
        output_norm: sizes.norm,
        fading: 1.0,
    };
    let usual = AttentionConfig {
        rope: None,
        gates: Some(Gates::Values),
        ..usual
    };
    weights.rename(&[
        (".linear_attn.g_proj.", ".self_attn.z_proj."),
        (".linear_attn.", ".self_attn."),
        (".self_attn.g_proj.", ".self_attn.o_gate."),
    ]);
    Decoder::build(sizes, weights, |index, name| {
        let mixer: Box<dyn Mixer> = match types[index].as_str() {
            "minicpm4" => {
                let name = format!("{name}.self_attn");
                Box::new(Attention::open(weights, &name, usual.clone())?)
            }
            "lightning-attn" => {
                let name = format!("{name}.linear_attn");
                Box::new(Lightning::open(weights, &name, linear.clone())?)
            }
            other => return Err(unknown_layer(other)),
        };
        let gated = Gated::open(weights, &format!("{name}.mlp"), sizes.hidden, inner)?;
        Ok((mixer, Box::new(gated)))
    })
}
