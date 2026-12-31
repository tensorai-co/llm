//! Ring-mini-linear from Ant Group: Ling 2 with linear attention in most layers.

use super::{
    ModelKind,
    bailing_moe::{Config, RENAMED},
};
use crate::{
    Decoder, Error, Result,
    chat::think,
    config::{Norm, Settings},
    decoder::Mixer,
    layers::{Attention, Experts, Lightning, LightningConfig},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "bailing_moe_linear",
    compared: &[
        "https://huggingface.co/inclusionAI/Ring-mini-linear-2.0/tree/01e368418a49a712bc1558ff302f0e97a714c0f5",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(mut settings: Settings, weights: &Weights) -> Result<Decoder> {
    // The last layer of each group has the usual attention, and so do those after the last
    // whole group.
    let group = settings.size("layer_group_size")?;
    let groups = settings.size("group_norm_size")?;
    settings.only("linear_silu", false)?;
    let config = Config::read(settings, weights.device())?;
    let sizes = &config.sizes;
    let (Some(rope), Some(norm)) = (config.attention.rope.clone(), config.attention.norm) else {
        return Err(Error::Config("`use_qk_norm` has to be true".into()));
    };
    let linear = LightningConfig {
        hidden: sizes.hidden,
        heads: sizes.heads,
        head_dim: sizes.head_dim,
        rope,
        norm,
        output_norm: Norm { groups, ..norm },
        fading: 1.0,
    };
    weights.rename(&[(".self_attn.o_norm.", ".attention.g_norm.")]);
    weights.rename(&[(".self_attn.g_proj.", ".attention.g_proj.")]);
    weights.rename(RENAMED);
    let last = sizes.layers.saturating_sub(1).max(1) as f32;
    Decoder::build(sizes, weights, |index, name| {
        let mixer = format!("{name}.self_attn");
        let is_usual = (index + 1).is_multiple_of(group) || index >= sizes.layers / group * group;
        let mixer: Box<dyn Mixer> = if is_usual {
            Box::new(Attention::open(weights, &mixer, config.attention.clone())?)
        } else {
            // Later layers forget slower.
            let fading = 1.0 - (index as f32 - 1.0) / last + 1e-5;
            let linear = LightningConfig {
                fading,
                ..linear.clone()
            };
            Box::new(Lightning::open(weights, &mixer, linear)?)
        };
        let name = format!("{name}.mlp");
        let has_experts = index >= config.first;
        let experts = &config.experts;
        let feed_forward = Experts::open_some(weights, &name, has_experts, config.inner, experts)?;
        Ok((mixer, feed_forward))
    })
}
