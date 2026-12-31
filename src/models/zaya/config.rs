use nn::Device;
use serde_json::{Map, Value};

use crate::{
    Error, Result,
    config::{Settings, Sizes},
    layers::Rope,
};

/// What a layer needs to know about its attention
#[derive(Clone)]
pub(super) struct AttentionConfig {
    pub hidden: usize,
    pub heads: usize,
    pub key_heads: usize,
    pub head_dim: usize,
    pub rope: Rope,
}

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// How many experts there are
    pub experts: usize,
    /// Values between the two layers of an expert
    pub inner: usize,
    /// Values in the layers that choose an expert
    pub choice: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "silu")?;
        settings.only("attention_bias", false)?;
        settings.only("lm_head_bias", false)?;
        settings.only("num_experts_per_tok", 1)?;
        // The code depends on these.
        for name in ["cca_time0", "cca_time1"] {
            settings.only(name, 2)?;
        }
        let types = settings.layer_types(sizes.layers)?.unwrap_or_default();
        if let Some(kind) = types.iter().find(|kind| *kind != "hybrid") {
            return Err(crate::config::unknown_layer(kind));
        }
        // For layers of another type, which no model has yet
        settings.ignore(&["sliding_window"]);

        // The groups also say how much of each head turns.
        settings.ignore(&["partial_rotary_factor"]);
        let mut ropes: Map<String, Value> = settings.required("rope_parameters")?;
        let rope = ropes.remove("hybrid").unwrap_or_default();
        settings.default("rope_parameters", rope);
        let rope = Rope::read(&mut settings, &sizes, device)?;

        if !sizes.heads.is_multiple_of(sizes.key_heads) || !sizes.head_dim.is_multiple_of(2) {
            let message = "`num_key_value_heads` does not divide `num_attention_heads`";
            return Err(Error::Config(message.into()));
        }
        let config = Self {
            attention: AttentionConfig {
                hidden: sizes.hidden,
                heads: sizes.heads,
                key_heads: sizes.key_heads,
                head_dim: sizes.head_dim,
                rope,
            },
            experts: settings.size("num_experts")?,
            inner: settings.size("moe_intermediate_size")?,
            choice: settings.size("router_hidden_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
