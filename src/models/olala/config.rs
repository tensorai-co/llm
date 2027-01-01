use crate::{
    Error, Result,
    config::{Norm, Settings, Sizes},
    layers::{RouterConfig, Total},
};

/// What the first part of a layer is
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    StateSpace,
    Attention,
}

#[derive(Clone, Copy)]
pub(super) struct StateSpaceConfig {
    pub hidden: usize,
    pub heads: usize,
    /// Values of each head
    pub size: usize,
    /// Values of a key
    pub dim: usize,
    /// How many pairs of a key and a value each token writes, and how many it reads
    pub many: usize,
    pub norm: Norm,
}

#[derive(Clone, Copy)]
pub(super) struct AttentionConfig {
    pub hidden: usize,
    pub heads: usize,
    /// Heads for noise, which are also the number of key heads
    pub noise: usize,
    pub size: usize,
    /// How many products make a key or a value
    pub rank: usize,
    /// How many of the last positions each one sees, without itself
    pub window: usize,
    /// For the scores
    pub limit: f32,
    pub context: usize,
    pub norm: Norm,
}

#[derive(Clone, Copy)]
pub(super) struct ExpertsConfig {
    pub hidden: usize,
    pub count: usize,
    pub per_token: usize,
    /// How many values the experts get and give
    pub narrow: usize,
    pub inner: usize,
    /// For the expert that every position uses
    pub shared: usize,
    pub router: RouterConfig,
}

pub(super) struct Config {
    pub sizes: Sizes,
    pub kinds: Vec<Kind>,
    pub states: StateSpaceConfig,
    pub attention: AttentionConfig,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        settings.rename("norm_epsilon", "rms_norm_eps");
        // The number of heads for noise counts.
        settings.only("num_key_value_heads", 0)?;
        let mut sizes = Sizes::read(&mut settings)?;
        let norm = Norm {
            offset: 1.0,
            ..sizes.norm
        };
        // No layer changes the length of a row, which is 1 from the start. So there is no
        // norm after the last one, and this only takes away what rounding has changed.
        sizes.norm.unit = true;

        // What makes the model what it is here
        for (name, value) in [
            ("complete_slw", false),
            ("cosnet", false),
            ("final_norm", false),
            ("gate_attn", true),
            ("geodesic_update", true),
            ("layer_norm_scaling", false),
            ("logits_scaling_ngpt", false),
            ("mamba3_add_trapezoid", true),
            ("mamba3_is_A_dd", true),
            ("mamba3_is_id_rms", true),
            ("mamba3_postgate_norm", false),
            ("mamba3_remove_BC_bias", false),
            ("mamba3_remove_conv", true),
            ("mamba3_rope", true),
            ("mixer_gn", false),
            ("mlp_linking", false),
            ("moe", true),
            ("moe_shared_expert_gate", false),
            ("ngram_embeddings", false),
            ("normalize_embeddings", false),
            ("normalize_embeddings_ngpt", true),
            ("normalize_lm_head", false),
            ("patch_level_training", false),
            ("qk_norm", true),
            ("reduce_lm_head", false),
            ("resformer", false),
            ("scalable_softmax", true),
            ("tie_lm_head", false),
            ("token_conv1d_attn", false),
            ("token_shift_attn", true),
            ("use_completed_p", true),
            ("use_uscaling", false),
            ("use_value_embedding", false),
            ("vwn", false),
            ("xsa", false),
            ("zero_centered_gamma", true),
            ("zero_centered_gate", true),
        ] {
            settings.only(name, value)?;
        }
        for (name, value) in [
            ("gate_act", "silu"),
            ("gate_type", "elementwise"),
            ("layers_mlp_config", ""),
            ("normalization_type", "rmsnorm"),
            ("rope_type", ""),
        ] {
            settings.only(name, value)?;
        }
        settings.only("mamba_ngroups", 1)?;
        settings.only("rope_theta", 0.0)?;
        // For training, or for kinds of layers that no model has here
        settings.ignore(&[
            "A_init_range",
            "artificial_seq_len",
            "base_depth",
            "cca_seq_kernel_size",
            "completed_p_alpha",
            "conv_kernel",
            "cosnet_rank",
            "ddl_type",
            "expand_factor",
            "fan_periodic_ratio",
            "fused_loss_computation",
            "gate_before_norm",
            "gate_gdn",
            "geo_loss_coeff",
            "head_dim_gdn",
            "head_dim_indexer",
            "intermediate_size",
            "intra_doc_masking",
            "layers_stem_config",
            "layers_ve_config",
            "legacy_gate",
            "mla_kv_rank",
            "mlp_type",
            "num_attention_heads_gdn",
            "num_attention_heads_indexer",
            "num_key_value_heads_gdn",
            "num_logits_to_keep",
            "patch_level_training_size",
            "rope_gdn",
            "scalar_proj_as_hidden_matrix",
            "sliding_window_size",
            "token_conv1d_gdn",
            "token_shift_gdn",
            "uscaling_tau",
            // Other names for settings of the experts
            "num_experts",
            "num_experts_per_tok",
        ]);
        for start in ["dsa_", "kda_", "ngram_embeddings_", "nsa_", "seednorm_"] {
            settings.ignore_parts(start);
        }
        for start in ["shrink_qk_", "time_step_", "vwn_"] {
            settings.ignore_parts(start);
        }

        let letters: String = settings.required("layers_config")?;
        let kind = |letter| match letter {
            'M' => Ok(Kind::StateSpace),
            'V' => Ok(Kind::Attention),
            _ => Err(Error::Config(format!(
                "`layers_config` has the layer `{letter}`, which is not supported"
            ))),
        };
        let kinds: Vec<_> = letters.chars().map(kind).collect::<Result<_>>()?;
        if kinds.len() != sizes.layers {
            let message = "`layers_config` and `num_hidden_layers` are for different sizes";
            return Err(Error::Config(message.into()));
        }

        let hidden = sizes.hidden;
        let size = settings.size("mamba_headdim")?;
        let signal = settings.size("num_signal_heads_diff")?;
        let noise = sizes.heads.saturating_sub(signal);
        if noise == 0 || !signal.is_multiple_of(noise) {
            let message = "`num_signal_heads_diff` does not fit to `num_attention_heads`";
            return Err(Error::Config(message.into()));
        }
        let config = Self {
            states: StateSpaceConfig {
                hidden,
                heads: 2 * hidden / size,
                size,
                dim: settings.size("mamba_d_state")?,
                many: settings.size("mamba_mimo_dim")?,
                norm,
            },
            attention: AttentionConfig {
                hidden,
                heads: sizes.heads,
                noise,
                size: sizes.head_dim,
                rank: settings.size("tpa_rank")?,
                window: settings.size("slw_wsize")?,
                limit: settings.required("softcap_attn")?,
                context: sizes.context,
                norm,
            },
            experts: ExpertsConfig {
                hidden,
                count: settings.size("moe_num_routed_experts")?,
                per_token: settings.size("moe_num_active_experts")?,
                narrow: settings.size("moe_routed_input_dim")?,
                inner: settings.size("moe_routed_intermediate_size")?,
                shared: settings.size("moe_shared_intermediate_size")?,
                router: RouterConfig {
                    total: Some(Total {
                        sum: settings.required("moe_routed_scaling_factor")?,
                        eps: 1e-20,
                    }),
                    together: false,
                    prefers_early: false,
                    groups: None,
                },
            },
            kinds,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
