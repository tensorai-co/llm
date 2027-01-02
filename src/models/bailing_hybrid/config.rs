use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{
        DeltaConfig, ExpertsConfig, Fading, Gates, LatentAttentionConfig, Rope, RouterConfig,
        Shares, Total,
    },
};

/// The settings of Ling 3.
pub(super) struct Config {
    pub sizes: Sizes,
    /// Of this many layers, the last one has normal attention.
    pub group: usize,
    pub attention: LatentAttentionConfig,
    pub linear: DeltaConfig,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
    /// The first layer with experts
    pub first: usize,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        settings.default("rope_interleave", true);
        let mut sizes = Sizes::read(&mut settings)?;
        let linear = DeltaConfig {
            hidden: sizes.hidden,
            heads: sizes.heads,
            head_dim: sizes.head_dim,
            window: settings.size("short_conv_kernel_size")?,
            fading: Fading::Limited(settings.required("kda_lower_bound")?),
            between: None,
            gates_between: None,
            writes: false,
            eps: sizes.norm.eps,
        };
        settings.only("kda_safe_gate", true)?;
        settings.only("linear_silu", true)?;
        settings.only("no_kda_lora", true)?;
        settings.only("use_kda_lora", false)?;
        settings.only("num_kv_heads_for_linear_attn", 0)?;
        settings.only("group_norm_size", 1)?;

        let still = settings.size("qk_nope_head_dim")?;
        let turning = settings.size("qk_rope_head_dim")?;
        settings.only("qk_head_dim", still + turning)?;
        settings.only("rotary_dim", turning)?;
        // The part that turns is already the size above.
        settings.ignore(&["partial_rotary_factor"]);
        sizes.head_dim = turning;
        settings.only("num_key_value_heads", sizes.heads)?;
        settings.only("gated_attention_proj_granularity_type", "head_wise")?;
        settings.only("use_mla_nope", false)?;
        settings.only("use_qkv_bias", false)?;
        settings.only("use_bias", false)?;
        settings.only("value_norm", false)?;
        settings.only("up_proj_norm", false)?;
        settings.only("use_nGPT", false)?;
        // It is only for the norms above, which are always there.
        settings.ignore(&["use_qk_norm"]);
        let attention = LatentAttentionConfig {
            hidden: sizes.hidden,
            heads: sizes.heads,
            compressed: settings.size("kv_lora_rank")?,
            compressed_queries: settings.optional("q_lora_rank")?,
            still,
            turning,
            value: settings.size("v_head_dim")?,
            apart: false,
            factors: [1.0; 2],
            gates: Some(Gates::Heads),
            norm: sizes.norm,
            rope: Some(Rope::read(&mut settings, &sizes, device)?),
        };

        settings.only("hidden_act", "silu")?;
        settings.only("norm_topk_prob", true)?;
        settings.only("score_function", "sigmoid")?;
        settings.only("scoring_func", "sigmoid")?;
        settings.only("topk_method", "noaux_tc")?;
        settings.only("moe_router_enable_expert_bias", true)?;
        settings.only("scale_router_input", false)?;
        settings.only("num_nextn_predict_layers", 0)?;
        // Without a size, there is no window.
        settings.only("use_sliding_window", false)?;
        settings.ignore(&["max_window_layers"]);
        // The scores are always in this type.
        settings.ignore(&["router_dtype"]);
        // Only for training
        settings.ignore(&["embedding_dropout", "output_dropout", "seq_aux"]);
        settings.ignore(&["mtp_loss_scaling_factor", "mtp_use_kda"]);
        let groups = [settings.size("n_group")?, settings.size("topk_group")?];
        let inner = settings.size("moe_intermediate_size")?;
        settings.only("moe_shared_expert_intermediate_size", inner)?;
        let shared: usize = settings.required("num_shared_experts")?;
        let config = Self {
            group: settings.size("layer_group_size")?,
            attention,
            linear,
            inner: settings.size("intermediate_size")?,
            first: settings.required("first_k_dense_replace")?,
            experts: ExpertsConfig {
                hidden: sizes.hidden,
                count: settings.size("num_experts")?,
                per_token: settings.size("num_experts_per_tok")?,
                inner,
                shared: Some(shared * inner).filter(|&size| size > 0),
                shares: Shares::Router(RouterConfig {
                    total: Some(Total {
                        sum: settings.required("routed_scaling_factor")?,
                        eps: 1e-20,
                    }),
                    together: false,
                    prefers_early: false,
                    groups: (groups[0] != groups[1]).then_some(groups),
                }),
            },
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
