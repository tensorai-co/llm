use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, Rope, StateSpaceConfig},
};

/// What one layer does. Each has a single part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Attention,
    Delta,
    StateSpace,
    FeedForward,
}

pub(super) struct Config {
    pub sizes: Sizes,
    pub kinds: Vec<Kind>,
    pub attention: AttentionConfig,
    pub states: StateSpaceConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    /// How many learned vectors come before each text
    pub start: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("mlp_hidden_act", "silu")?;
        settings.only("kq_norm", "none")?;
        settings.only("rope", true)?;
        settings.only("num_experts", 1)?;
        settings.only("num_experts_per_tok", 1)?;
        for name in ["attn_hidden_size", "kq_head_dim", "v_head_dim"] {
            settings.only(name, -1)?;
        }
        // There would be a second part in the other layers.
        settings.only("intermediate_size", 0)?;
        settings.no_value("sliding_window")?;
        // How NVIDIA's code runs it, and what that code does not use
        settings.ignore(&[
            "attn_implementation",
            "attn_implementation_new",
            "calc_logits_for_entire_prompt",
            "d_conv",
            "global_attn_idx",
            "hidden_act",
            "hybrid_decoder_layer",
            "layer_type",
            "mamba_conv_bias",
            "mamba_dt_rank",
            "mamba_inner_layernorms",
            "new_seq_length",
            "use_mamba_kernels",
        ]);

        let types = settings.layer_types(sizes.layers)?;
        let types = types.ok_or_else(|| Error::Config("`layer_types` is missing".into()))?;
        let kinds = types.iter().map(|kind| match kind.as_str() {
            "a" => Ok(Kind::Attention),
            "deltanet" => Ok(Kind::Delta),
            "m" | "m2" => Ok(Kind::StateSpace),
            "f" => Ok(Kind::FeedForward),
            other => Err(unknown_layer(other)),
        });
        let kinds = kinds.collect::<Result<_>>()?;

        longer(&mut settings, &sizes)?;
        let attention = AttentionConfig::new(&sizes, Rope::read(&mut settings, &sizes, device)?);
        settings.only("mamba_proj_bias", false)?;
        let head_dim = settings.size("mamba2_headdim")?;
        let values = settings.size("mamba_expand")? * sizes.hidden;
        if !values.is_multiple_of(head_dim) {
            let message = "`mamba2_headdim` does not divide the size of the states";
            return Err(Error::Config(message.into()));
        }
        let states = StateSpaceConfig {
            hidden: sizes.hidden,
            heads: values / head_dim,
            head_dim,
            state: settings.size("mamba_d_state")?,
            groups: 1,
            window: settings.size("mamba_d_conv")?,
            window_bias: true,
            norm_groups: Some(1),
            factors: None,
            eps: 1e-5,
        };
        let expand: f64 = settings.required("ffn_expand_ratio")?;
        let config = Self {
            kinds,
            attention,
            states,
            inner: (expand * sizes.hidden as f64) as usize / 128 * 128,
            start: settings.optional("num_memory_tokens")?.unwrap_or(0),
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}

/// Positions turn slower, for more of them than the model was first trained on. NVIDIA's code
/// changes `rope_theta` for it.
fn longer(settings: &mut Settings, sizes: &Sizes) -> Result<()> {
    const BASE: &str = "rope_theta";
    let first: Option<f64> = settings.optional("orig_max_position_embeddings")?;
    let kind: Option<String> = settings.optional("rope_type")?;
    match (kind.as_deref(), first) {
        (None | Some("default"), _) => Ok(()),
        (Some("ntk"), Some(first)) => {
            let base: f64 = settings.required(BASE)?;
            let dim = sizes.head_dim as f64;
            let times = 2.0 * sizes.context as f64 / first - 1.0;
            settings.default(BASE, base * times.powf(dim / (dim - 2.0)));
            Ok(())
        }
        (Some(other), _) => {
            let message = format!("`rope_type` is \"{other}\", which is not supported here");
            Err(Error::Config(message))
        }
    }
}
