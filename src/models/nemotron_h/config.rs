use serde_json::Value;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, RouterConfig, StateSpaceConfig, Total},
};

/// Experts without gates.
#[derive(Clone)]
pub(super) struct ExpertsConfig {
    pub count: usize,
    pub per_token: usize,
    /// Values between the two layers of an expert
    pub inner: usize,
    /// The same for the expert that every position uses
    pub shared: usize,
    /// How many values the experts get and give, if fewer than the other layers
    pub narrow: Option<usize>,
    pub router: RouterConfig,
}

/// The one thing that a layer does.
#[derive(Clone)]
pub(super) enum Kind {
    Attention,
    StateSpace,
    /// With this many values between its two layers
    Plain(usize),
    Experts(ExpertsConfig),
}

pub(super) struct Config {
    pub sizes: Sizes,
    pub kinds: Vec<Kind>,
    pub attention: AttentionConfig,
    pub state_space: StateSpaceConfig,
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        // The files have up to three names for the same number.
        let eps: Value = settings.required("layer_norm_epsilon")?;
        settings.ignore(&["norm_eps", "rms_norm_eps"]);
        settings.default("rms_norm_eps", eps);
        let names = names(&mut settings)?;
        settings.default("num_hidden_layers", names.len());
        let sizes = Sizes::read(&mut settings)?;
        for (name, supported) in [
            ("mamba_hidden_act", "silu"),
            ("mlp_hidden_act", "relu2"),
            ("mamba_ssm_cache_dtype", "float32"),
        ] {
            settings.only(name, supported)?;
        }
        for name in [
            "mamba_proj_bias",
            "mlp_bias",
            "residual_in_fp32",
            "use_bias",
        ] {
            settings.only(name, false)?;
        }
        settings.only("sliding_window", Value::Null)?;
        // Some files have the size of a head under a second name.
        settings.only("attention_head_dim", sizes.head_dim)?;
        StateSpaceConfig::no_limit(&mut settings)?;
        settings.ignore(&[
            // How the work is split up, which does not change the result
            "chunk_size",
            "num_logits_to_keep",
            "use_mamba_kernels",
            // Only for training
            "hidden_dropout",
            "rescale_prenorm_residual",
            "time_step_floor",
            "time_step_max",
            "time_step_min",
            "time_step_rank",
            // The sizes below say the same.
            "expand",
            "mamba_num_groups",
            "mamba_state_dim",
            "num_query_groups",
            // Attention does not turn with the positions.
            "partial_rotary_factor",
            "rope_theta",
            // For layers that guess several tokens at once
            "mtp_hybrid_override_pattern",
            "mtp_layers_block_type",
            "num_nextn_predict_layers",
        ]);

        let groups = settings.size("n_groups")?;
        let state_space = StateSpaceConfig {
            hidden: sizes.hidden,
            heads: settings.size("mamba_num_heads")?,
            head_dim: settings.size("mamba_head_dim")?,
            state: settings.size("ssm_state_size")?,
            groups,
            window: settings.size("conv_kernel")?,
            window_bias: settings.required("use_conv_bias")?,
            norm_groups: Some(groups),
            factors: None,
            eps: sizes.norm.eps,
        };
        if !state_space.heads.is_multiple_of(groups) {
            let message = "`n_groups` does not divide `mamba_num_heads`";
            return Err(Error::Config(message.into()));
        }
        let kinds = kinds(&mut settings, &names, sizes.layers)?;
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        settings.finish()?;
        Ok(Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                ..AttentionConfig::new(&sizes, None)
            },
            state_space,
            kinds,
            sizes,
        })
    }
}

/// What the files call each layer
fn names(settings: &mut Settings) -> Result<Vec<String>> {
    let pattern: Option<String> = settings.optional("hybrid_override_pattern")?;
    let types: Option<Vec<String>> = settings.optional("layers_block_type")?;
    let letters = |pattern: String| pattern.chars().map(String::from).collect();
    let names = types.or(pattern.map(letters));
    names.ok_or_else(|| Error::Config("`layers_block_type` is missing".into()))
}

fn kinds(settings: &mut Settings, names: &[String], layers: usize) -> Result<Vec<Kind>> {
    let plain = settings.size("intermediate_size").map(Kind::Plain)?;
    let experts = if settings.has("n_routed_experts") {
        settings.only("n_group", 1)?;
        settings.only("topk_group", 1)?;
        settings.only("n_shared_experts", 1)?;
        settings.only("norm_topk_prob", true)?;
        settings.ignore(&["moe_shared_expert_overlap"]);
        Some(Kind::Experts(ExpertsConfig {
            count: settings.size("n_routed_experts")?,
            per_token: settings.size("num_experts_per_tok")?,
            inner: settings.size("moe_intermediate_size")?,
            shared: settings.size("moe_shared_expert_intermediate_size")?,
            narrow: settings.optional("moe_latent_size")?,
            router: RouterConfig {
                total: Some(Total {
                    sum: settings.required("routed_scaling_factor")?,
                    eps: 1e-20,
                }),
                together: false,
                prefers_early: false,
                groups: None,
            },
        }))
    } else {
        None
    };
    if names.len() != layers {
        let message = format!("there are {} kinds of layers for {layers}", names.len());
        return Err(Error::Config(message));
    }
    let kinds = names.iter().map(|name| match (name.as_str(), &experts) {
        ("M" | "mamba" | "linear_attention", _) => Ok(Kind::StateSpace),
        ("*" | "attention" | "full_attention", _) => Ok(Kind::Attention),
        ("-" | "mlp", _) => Ok(plain.clone()),
        ("E" | "moe", Some(experts)) => Ok(experts.clone()),
        (other, _) => Err(unknown_layer(other)),
    });
    kinds.collect()
}
