use serde_json::Value;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::StateSpaceEachConfig,
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub state_space: StateSpaceEachConfig,
    /// Values between the two matrices of the second part of each layer
    pub inner: usize,
    /// One layer out of this many has attention, and which one of them
    attention: [usize; 2],
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "silu")?;
        settings.only("mamba_proj_bias", false)?;
        settings.only("sliding_window", Value::Null)?;
        // The larger models have experts.
        settings.only("num_experts", 1)?;
        settings.ignore(&[
            "expert_layer_offset",
            "expert_layer_period",
            "num_experts_per_tok",
            // How the work is done, which does not change the result
            "num_logits_to_keep",
            "use_associative_scan",
            "use_mamba_kernels",
            "use_mambapy",
        ]);
        let expand = settings.size("mamba_expand")?;
        let state_space = StateSpaceEachConfig {
            hidden: sizes.hidden,
            heads: expand * sizes.hidden,
            state: settings.size("mamba_d_state")?,
            rank: settings.size("mamba_dt_rank")?,
            window: settings.size("mamba_d_conv")?,
            window_bias: settings.required("mamba_conv_bias")?,
            norm: Some(sizes.norm),
        };
        let inner = settings.size("intermediate_size")?;
        let period = settings.size("attn_layer_period")?;
        let attention = [period, settings.required("attn_layer_offset")?];
        settings.finish()?;
        Ok(Self {
            sizes,
            state_space,
            inner,
            attention,
        })
    }

    pub fn has_attention(&self, layer: usize) -> bool {
        let [period, offset] = self.attention;
        layer % period == offset
    }
}
