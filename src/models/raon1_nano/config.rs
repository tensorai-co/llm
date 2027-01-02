use serde_json::{Map, Value};

use crate::{
    Error, Result,
    config::{Settings, Sizes},
    layers::{
        Activation, DeltaConfig, ExpertsConfig, Fading, Gates, LatentAttentionConfig, RouterConfig,
        Shares, Total,
    },
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: LatentAttentionConfig,
    pub linear: DeltaConfig,
    /// Which layers have linear attention
    pub is_linear: Vec<bool>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    pub streams: StreamsConfig,
    /// The size of the part for each layer, from the second embedding
    pub extra: Option<usize>,
    pub activation: Activation,
    /// For all layers after the first ones, if there are any, and how many layers have none
    pub experts: Option<(ExpertsConfig, usize)>,
    /// A fixed vector changes what the experts of these layers give, and this is how much.
    pub effort: Option<(Vec<usize>, f32)>,
}

/// See [`Streams`](super::streams::Streams).
#[derive(Clone, Copy)]
pub(super) struct StreamsConfig {
    pub count: usize,
    /// The most that a stream takes of a result
    pub most: f32,
    pub eps: f32,
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        settings.default("tie_word_embeddings", true);
        let sizes = Sizes::read(&mut settings)?;
        let activation = if settings.is("hidden_act", "situ") {
            settings.ignore(&["hidden_act"]);
            Activation::Limited {
                gate: settings.required("activation_situ_beta")?,
                value: settings.required("activation_situ_linear_beta")?,
            }
        } else {
            settings.only("hidden_act", "silu")?;
            Activation::Silu
        };
        // Nothing depends on the position.
        settings.only("mla_use_nope", true)?;
        settings.only("rope_parameters", Value::Null)?;
        let extra = settings.optional("per_layer_embedding_dim")?;
        if extra.is_some() {
            settings.only("per_layer_embedding_layout_version", 2)?;
        }
        let experts = match settings.optional("num_experts")? {
            Some(count) => Some(experts(&mut settings, &sizes, count)?),
            None => None,
        };
        let effort = settings.group("reasoning_effort_steering")?;
        let effort = effort.map(effort_of).transpose()?;
        let missing = || Error::Config("`rda_config` is missing".into());
        let mut linear = settings.group("rda_config")?.ok_or_else(missing)?;
        linear.only("full_rank_gate", true)?;
        // These are all others.
        linear.ignore(&["mla_layers"]);
        // Here, the first layer has the number 1.
        let layers: Vec<usize> = linear.required("rda_layers")?;
        let fastest: Option<f32> = linear.optional("gate_lower_bound")?;
        let has_gates = settings.optional("mla_use_output_gate")?.unwrap_or(true);
        let mut norm = sizes.norm;
        norm.eps = settings.optional("mla_latent_norm_eps")?.unwrap_or(1e-6);
        let config = Self {
            attention: LatentAttentionConfig {
                hidden: sizes.hidden,
                heads: sizes.heads,
                compressed: settings.size("kv_lora_rank")?,
                compressed_queries: Some(settings.size("q_lora_rank")?),
                still: settings.size("qk_nope_head_dim")?,
                turning: settings.size("qk_rope_head_dim")?,
                value: settings.size("v_head_dim")?,
                apart: false,
                factors: [1.0; 2],
                gates: has_gates.then_some(Gates::Values),
                norm,
                rope: None,
            },
            linear: DeltaConfig {
                hidden: sizes.hidden,
                heads: linear.size("num_heads")?,
                head_dim: linear.size("head_dim")?,
                window: linear.size("conv_kernel_size")?,
                fading: Fading::Limited(fastest.unwrap_or(-5.0)),
                between: Some(settings.optional("rda_decay_rank")?.unwrap_or(128)),
                gates_between: None,
                writes: true,
                eps: sizes.norm.eps,
            },
            is_linear: (1..=sizes.layers).map(|n| layers.contains(&n)).collect(),
            inner: settings.size("intermediate_size")?,
            streams: StreamsConfig {
                count: settings.optional("raon_mhc_streams")?.unwrap_or(4),
                most: settings.optional("raon_mhc_post_factor")?.unwrap_or(2.0),
                eps: settings.optional("raon_mhc_selector_eps")?.unwrap_or(1e-5),
            },
            extra,
            activation,
            experts,
            effort,
            sizes,
        };
        linear.finish()?;
        settings.finish()?;
        Ok(config)
    }
}

/// Also returns how many layers at the start have none.
fn experts(settings: &mut Settings, sizes: &Sizes, count: usize) -> Result<(ExpertsConfig, usize)> {
    settings.only("moe_layer_freq", 1)?;
    settings.only("moe_router_activation_func", "sigmoid")?;
    settings.only("moe_renormalize", true)?;
    let inner = settings.size("moe_intermediate_size")?;
    let shared: usize = settings.required("num_shared_experts")?;
    let config = ExpertsConfig {
        hidden: sizes.hidden,
        count,
        per_token: settings.size("num_experts_per_token")?,
        inner,
        shared: (shared > 0).then_some(shared * inner),
        shares: Shares::Router(RouterConfig {
            total: Some(Total {
                sum: settings.required("routed_scaling_factor")?,
                eps: 1e-20,
            }),
            together: false,
            prefers_early: false,
            groups: None,
        }),
    };
    Ok((config, settings.required("first_k_dense_replace")?))
}

/// The layers that change with the effort, and how much they do for the usual one
fn effort_of(mut settings: Settings) -> Result<(Vec<usize>, f32)> {
    let usual: String = settings.required("default")?;
    let much: Map<String, Value> = settings.required("alpha")?;
    let much = much.get(&usual).and_then(Value::as_f64);
    let missing = || Error::Config(format!("`alpha` has no number for the effort `{usual}`"));
    let much = much.ok_or_else(missing)?;
    let layers = settings.required("layers")?;
    settings.finish()?;
    Ok((layers, much as f32))
}
