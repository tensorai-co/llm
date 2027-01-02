use serde_json::Value;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{ExpertsConfig, Shares, StateSpaceEachConfig},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub state_space: StateSpaceEachConfig,
    /// Values between the two matrices of the second part of each layer
    pub inner: usize,
    /// One layer out of this many has attention, and which one of them
    attention: [usize; 2],
    /// The same for experts, if the model has them
    experts: Option<(ExpertsConfig, [usize; 2])>,
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "silu")?;
        settings.only("mamba_proj_bias", false)?;
        settings.only("sliding_window", Value::Null)?;
        // How the work is done, which does not change the result
        settings.ignore(&[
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
        // Only the larger models have experts. Small ones can still have the settings.
        let count = settings.optional("num_experts")?.unwrap_or(1);
        let per_token = settings.optional("num_experts_per_tok")?;
        let place = [
            settings.optional("expert_layer_period")?.unwrap_or(2),
            settings.optional("expert_layer_offset")?.unwrap_or(1),
        ];
        let experts = (count > 1).then(|| {
            let experts = ExpertsConfig {
                hidden: sizes.hidden,
                count,
                per_token: per_token.unwrap_or(2),
                inner,
                shared: None,
                shares: Shares::All,
            };
            (experts, place)
        });
        settings.finish()?;
        Ok(Self {
            sizes,
            state_space,
            inner,
            attention,
            experts,
        })
    }

    pub fn has_attention(&self, layer: usize) -> bool {
        is_one_of(layer, self.attention)
    }

    /// The experts of a layer, if it has them
    pub fn experts(&self, layer: usize) -> Option<&ExpertsConfig> {
        let (experts, place) = self.experts.as_ref()?;
        is_one_of(layer, *place).then_some(experts)
    }
}

/// Whether a layer is the one at `offset` in each group of `period` layers.
fn is_one_of(layer: usize, [period, offset]: [usize; 2]) -> bool {
    layer.checked_rem(period) == Some(offset)
}
