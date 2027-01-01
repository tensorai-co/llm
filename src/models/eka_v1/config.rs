use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{ExpertsConfig, LatentAttentionConfig, StateSpaceConfig},
    models::deepseek_v3,
};

/// The one thing that a layer does.
#[derive(Debug, Clone, Copy)]
pub(super) enum Kind {
    Attention,
    StateSpace,
    Experts,
}

pub(super) struct Config {
    pub sizes: Sizes,
    pub kinds: Vec<Kind>,
    pub attention: LatentAttentionConfig,
    pub state_space: StateSpaceConfig,
    pub experts: ExpertsConfig,
    /// How many values the experts get and give
    pub narrow: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let pattern: String = settings.required("hybrid_override_pattern")?;
        for name in [
            "enable_mamba",
            "is_hybrid_model",
            "multi_latent_attention",
            "qk_layernorm",
        ] {
            settings.only(name, true)?;
        }
        settings.only("value_residual_subtraction", false)?;
        settings.ignore(&[
            // The pattern says the same.
            "moe_layer_freq",
            // Has no effect on this kind of attention
            "rotary_interleaved",
            // For training, and for layers that guess several tokens at once
            "tst_enabled",
            "mtp_loss_scaling_factor",
            "mtp_num_layers",
        ]);
        let (heads, groups) = (
            settings.size("mamba_num_heads")?,
            settings.size("mamba_num_groups")?,
        );
        if !heads.is_multiple_of(groups) {
            let message = "`mamba_num_groups` does not divide `mamba_num_heads`";
            return Err(Error::Config(message.into()));
        }
        let (head_dim, state) = (
            settings.size("mamba_head_dim")?,
            settings.size("mamba_state_dim")?,
        );
        let window = settings.optional("mamba_d_conv")?.unwrap_or(4);
        // How the work is split up, which does not change the result
        settings.ignore(&["mamba_chunk_size"]);
        let narrow = settings.size("moe_latent_size")?;

        let usual = deepseek_v3::Config::read(settings, device)?;
        let kinds = pattern.chars().map(|kind| match kind {
            'M' => Ok(Kind::StateSpace),
            'E' => Ok(Kind::Experts),
            '*' => Ok(Kind::Attention),
            other => Err(unknown_layer(&other.to_string())),
        });
        let kinds: Vec<_> = kinds.collect::<Result<_>>()?;
        if kinds.len() != usual.sizes.layers {
            let layers = usual.sizes.layers;
            let message = format!("there are {} kinds of layers for {layers}", kinds.len());
            return Err(Error::Config(message));
        }
        Ok(Self {
            state_space: StateSpaceConfig {
                hidden: usual.sizes.hidden,
                heads,
                head_dim,
                state,
                groups,
                window,
                window_bias: true,
                norm_groups: Some(groups),
                factors: None,
                // Not the one from the settings
                eps: 1e-5,
            },
            attention: usual.attention,
            experts: usual.experts,
            sizes: usual.sizes,
            kinds,
            narrow,
        })
    }
}
