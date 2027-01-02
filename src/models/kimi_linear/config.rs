use serde_json::Value;

use crate::{
    Error, Result,
    config::{Norm, Settings, Sizes, unknown_layer},
    layers::{
        DeltaConfig, ExpertsConfig, Fading, LatentAttentionConfig, RouterConfig, Shares, Total,
    },
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: LatentAttentionConfig,
    pub linear: DeltaConfig,
    /// Which layers have linear attention
    pub is_linear: Vec<bool>,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
    /// The first layer with experts
    pub first: usize,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        settings.rename("model_max_length", "max_position_embeddings");
        // It is not the size of any head.
        settings.ignore(&["head_dim"]);
        let turning = settings.size("qk_rope_head_dim")?;
        settings.default("head_dim", turning);
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "silu")?;
        settings.only("attention_bias", false)?;
        settings.only("num_key_value_heads", sizes.heads)?;
        // Nothing depends on the position.
        settings.only("mla_use_nope", true)?;
        settings.only("rope_scaling", Value::Null)?;
        settings.ignore(&["rope_theta"]);

        let missing = || Error::Config("`linear_attn_config` is missing".into());
        let mut linear = settings.group("linear_attn_config")?.ok_or_else(missing)?;
        // Here, the first layer has the number 1.
        let layers: Vec<usize> = linear.required("kda_layers")?;
        let others: Vec<usize> = linear.required("full_attn_layers")?;
        for layer in 1..=sizes.layers {
            if layers.contains(&layer) == others.contains(&layer) {
                return Err(unknown_layer(&format!("number {layer}")));
            }
        }
        let head_dim = linear.size("head_dim")?;
        let linear_attention = DeltaConfig {
            hidden: sizes.hidden,
            heads: linear.size("num_heads")?,
            head_dim,
            window: linear.size("short_conv_kernel_size")?,
            fading: Fading::Open,
            between: Some(head_dim),
            gates_between: Some(head_dim),
            writes: false,
            eps: sizes.norm.eps,
        };
        linear.finish()?;

        settings.only("moe_layer_freq", 1)?;
        settings.only("moe_renormalize", true)?;
        settings.only("moe_router_activation_func", "sigmoid")?;
        settings.only("num_nextn_predict_layers", 0)?;
        // With only one group, it does not matter.
        settings.only("num_expert_group", 1)?;
        settings.only("topk_group", 1)?;
        settings.ignore(&["use_grouped_topk"]);
        let inner = settings.size("moe_intermediate_size")?;
        let shared: usize = settings.required("num_shared_experts")?;
        let config = Self {
            attention: LatentAttentionConfig {
                hidden: sizes.hidden,
                heads: sizes.heads,
                compressed: settings.size("kv_lora_rank")?,
                compressed_queries: settings.optional("q_lora_rank")?,
                still: settings.size("qk_nope_head_dim")?,
                turning,
                value: settings.size("v_head_dim")?,
                apart: false,
                factors: [1.0; 2],
                gates: None,
                // Not the one from the settings
                norm: Norm {
                    eps: 1e-6,
                    ..sizes.norm
                },
                rope: None,
            },
            linear: linear_attention,
            is_linear: (1..=sizes.layers).map(|n| layers.contains(&n)).collect(),
            inner: settings.size("intermediate_size")?,
            first: settings.required("first_k_dense_replace")?,
            experts: ExpertsConfig {
                hidden: sizes.hidden,
                count: settings.size("num_experts")?,
                per_token: settings.size("num_experts_per_token")?,
                inner,
                shared: Some(shared * inner).filter(|&size| size > 0),
                shares: Shares::Router(RouterConfig {
                    total: Some(Total {
                        sum: settings.required("routed_scaling_factor")?,
                        eps: 1e-20,
                    }),
                    together: false,
                    prefers_early: false,
                    groups: None,
                }),
            },
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
