use crate::{
    Error, Result,
    config::{Norm, Settings, Sizes},
    layers::StateSpaceEachConfig,
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub states: StateSpaceEachConfig,
    /// How many positions attention sees in the first half of the layers
    pub window: Option<usize>,
    /// Values between the two matrices of the second part of each layer
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        settings.rename("layer_norm_eps", "rms_norm_eps");
        settings.default("tie_word_embeddings", true);
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.norm = Norm::layer(sizes.norm.eps);
        settings.only("hidden_act", "silu")?;
        settings.only("mlp_bias", false)?;
        settings.only("lm_head_bias", false)?;
        settings.only("mamba_proj_bias", false)?;
        // Every second layer has attention.
        settings.only("mb_per_layer", 2)?;
        // The layers do not know where each position is.
        settings.ignore(&[
            "_attn_implementation",
            "embd_pdrop",
            "resid_pdrop",
            "rope_theta",
        ]);
        if !sizes.layers.is_multiple_of(4) || !sizes.heads.is_multiple_of(2) {
            let message =
                "`num_hidden_layers` has to be a multiple of 4, and `num_attention_heads` of 2";
            return Err(Error::Config(message.into()));
        }
        // Nobody writes these down.
        for (name, usual) in [
            ("mamba_d_state", 16),
            ("mamba_d_conv", 4),
            ("mamba_expand", 2),
        ] {
            settings.default(name, usual);
        }
        settings.default("mamba_dt_rank", sizes.hidden.div_ceil(16));
        let states = StateSpaceEachConfig {
            hidden: sizes.hidden,
            heads: settings.size("mamba_expand")? * sizes.hidden,
            state: settings.size("mamba_d_state")?,
            rank: settings.size("mamba_dt_rank")?,
            window: settings.size("mamba_d_conv")?,
            window_bias: settings.optional("mamba_conv_bias")?.unwrap_or(true),
            norm: None,
        };
        let config = Self {
            states,
            window: settings.optional("sliding_window")?,
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
