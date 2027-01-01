use nn::Device;
use serde_json::{Map, Value};

use crate::{
    Error, Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, ExpertsConfig, Gates, RouterConfig, Shares, Total},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// Of each layer
    pub attention: Vec<AttentionConfig>,
    /// Which layers have experts
    pub has_experts: Vec<bool>,
    pub experts: ExpertsConfig,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "silu")?;
        settings.only("attention_bias", false)?;
        settings.only("use_bidirectional_attention", false)?;
        settings.only("norm_topk_prob", true)?;
        settings.only("moe_apply_router_weight_on_input", false)?;
        settings.only("moe_router_logit_softcapping", 0.0)?;
        // `mlp_layer_types` says the same.
        settings.ignore(&["decoder_sparse_step", "mlp_only_layers"]);

        let gating: Option<Value> = settings.optional("gating")?;
        let gates = match gating.unwrap_or(true.into()) {
            Value::Bool(true) => Gates::Heads,
            Value::String(kind) if kind == "per-head" => Gates::Heads,
            Value::String(kind) if kind == "per-element" => Gates::Values,
            other => return Err(Error::Config(format!("`gating` cannot be {other}"))),
        };
        let same = if gates == Gates::Heads {
            "per_head"
        } else {
            "per_element"
        };
        settings.only("gating_types", vec![same; sizes.layers])?;

        let heads: Option<Vec<usize>> = settings.optional("num_attention_heads_per_layer")?;
        let heads = heads.unwrap_or_else(|| vec![sizes.heads; sizes.layers]);
        let is_wrong = |&heads: &usize| heads == 0 || !heads.is_multiple_of(sizes.key_heads);
        if heads.len() != sizes.layers || heads.iter().any(is_wrong) {
            let message = "`num_attention_heads_per_layer` does not fit the other settings";
            return Err(Error::Config(message.into()));
        }
        let only_full = has_no_window(&mut settings)?;
        let change = |attention| AttentionConfig {
            norm: Some(sizes.norm),
            gates: Some(gates),
            open_gates: Some(1.0),
            ..attention
        };
        let mut attention = AttentionConfig::of_layers(&mut settings, &sizes, device, change)?;
        for (layer, heads) in attention.iter_mut().zip(heads) {
            layer.heads = heads;
        }
        if only_full && attention.iter().any(|layer| layer.window.is_some()) {
            let message = "`rope_parameters` has no `sliding_attention`";
            return Err(Error::Config(message.into()));
        }

        let after_first = || (0..sizes.layers).map(|layer| layer > 0).collect();
        let router = RouterConfig {
            total: Some(Total {
                sum: settings
                    .optional("moe_routed_scaling_factor")?
                    .unwrap_or(1.0),
                eps: 0.0,
            }),
            together: false,
            prefers_early: false,
            groups: None,
        };
        let config = Self {
            attention,
            has_experts: settings
                .expert_layers(sizes.layers)?
                .unwrap_or_else(after_first),
            experts: ExpertsConfig {
                hidden: sizes.hidden,
                count: settings.size("num_experts")?,
                per_token: settings.size("num_experts_per_tok")?,
                inner: settings.size("moe_intermediate_size")?,
                shared: Some(settings.size("shared_expert_intermediate_size")?),
                shares: Shares::Router(router),
            },
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}

/// Whether the settings only say how positions turn for layers that see all of them. The other
/// kind then gets the same, and no layer can have it.
fn has_no_window(settings: &mut Settings) -> Result<bool> {
    const NAME: &str = "rope_parameters";
    // The groups have this, too, and count.
    settings.ignore(&["partial_rotary_factor"]);
    let mut groups: Map<String, Value> = settings.required(NAME)?;
    let full = groups.get("full_attention").cloned();
    let full = full.ok_or_else(|| Error::Config(format!("`{NAME}` has no `full_attention`")))?;
    let has_none = !groups.contains_key("sliding_attention");
    groups.entry("sliding_attention").or_insert(full);
    settings.default(NAME, groups);
    Ok(has_none)
}
