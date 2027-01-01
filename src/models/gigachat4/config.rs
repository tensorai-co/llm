use nn::Device;

use crate::{
    Result,
    config::{Norm, Settings},
    layers::{Activation, GatedDeltaConfig, Gates, Inputs},
    models::deepseek_v3,
};

pub(super) struct Config {
    /// What is the same as in DeepSeek V3
    pub all: deepseek_v3::Config,
    pub linear: GatedDeltaConfig,
    /// Which layers have linear attention
    pub is_linear: Vec<bool>,
    pub activation: Activation,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        settings.only("norm_type", "GatedNorm")?;
        settings.only("layernorm_type", "pre_post")?;
        settings.only("gated_attention", true)?;
        settings.only("use_shared_expert_sigmoid", false)?;
        settings.only("use_mla_scaling_factor", true)?;
        settings.only("num_krope_heads", 1)?;
        settings.only("linear_attention_type", "GigaChat4GatedDeltaNet")?;
        settings.only("linear_use_short_conv", true)?;
        settings.only("linear_gating_type", "gated_rmsnorm_sigmoid")?;
        // For training, and for layers that guess several tokens at once
        settings.ignore(&["nextn_is_sparse", "nextn_is_linear"]);
        let gate: f32 = settings.required("layernorm_gating_weight")?;
        let limit = settings.optional("final_logit_softcapping")?;
        let most: f32 = settings.optional("swiglu_limit")?.unwrap_or(0.0);
        let attention: Vec<usize> = settings.required("full_attention_layers")?;
        let result_factor = settings.required("linear_sigmoid_gate_scale")?;
        let result_eps = settings.optional("linear_attn_o_norm_eps")?;
        // In these layers, an index chooses the keys that each position sees, if there are more
        // than this. `nn` cannot do that yet, and without it the scores would differ.
        let all_seen: Option<usize> = settings.optional("index_topk")?;
        settings.ignore(&[
            "dense_attention_layers",
            "index_n_heads",
            "index_head_dim",
            "indexer_rotate_activation_enabled",
        ]);
        let mut all = deepseek_v3::Config::take(&mut settings, device)?;
        let linear = GatedDeltaConfig::read(&mut settings, &all.sizes, Inputs::ByHead)?;
        settings.finish()?;

        let sizes = &mut all.sizes;
        sizes.factors.limit = limit;
        sizes.context = all_seen.map_or(sizes.context, |seen| seen.min(sizes.context));
        sizes.norm.gate = Some(gate);
        let hidden = sizes.hidden;
        all.attention.gates = Some(Gates::Values);
        all.attention.norm.gate = Some(gate);
        let factor = |size: usize| (hidden as f32 / size as f32).sqrt();
        let queries = all.attention.compressed_queries.map_or(1.0, factor);
        all.attention.factors = [queries, factor(all.attention.compressed)];
        Ok(Self {
            linear: GatedDeltaConfig {
                norm: Norm::rms(result_eps.unwrap_or(linear.norm.eps)),
                sigmoid: Some(result_factor),
                ..linear
            },
            is_linear: (0..all.sizes.layers)
                .map(|index| !attention.contains(&index))
                .collect(),
            activation: if most > 0.0 {
                Activation::Cut(most)
            } else {
                Activation::Silu
            },
            all,
        })
    }
}
