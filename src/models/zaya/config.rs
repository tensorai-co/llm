use nn::Device;
use serde_json::{Map, Value};

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::Rope,
};

/// Layers that see all positions, and those that see only the last ones
const ALL: &str = "hybrid";
const NEAR: &str = "hybrid_sliding";

/// What a layer needs to know about its attention
#[derive(Clone)]
pub(super) struct AttentionConfig {
    pub hidden: usize,
    pub heads: usize,
    pub key_heads: usize,
    pub head_dim: usize,
    pub rope: Rope,
    /// How many of the last positions each one sees; the default is all of them
    pub window: Option<usize>,
}

pub(super) struct Config {
    pub sizes: Sizes,
    /// For each layer
    pub attention: Vec<AttentionConfig>,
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
        let types = settings.layer_types(sizes.layers)?;
        let types = types.unwrap_or_else(|| vec![ALL.into(); sizes.layers]);
        let window = settings.optional("sliding_window")?;

        // The groups also say how much of each head turns.
        settings.ignore(&["partial_rotary_factor"]);
        let ropes: Map<String, Value> = settings.required("rope_parameters")?;
        let mut kind = |name, window| -> Result<_> {
            let rope = ropes.get(name).cloned().unwrap_or_default();
            settings.default("rope_parameters", rope);
            Ok(AttentionConfig {
                hidden: sizes.hidden,
                heads: sizes.heads,
                key_heads: sizes.key_heads,
                head_dim: sizes.head_dim,
                rope: Rope::read(&mut settings, &sizes, device)?,
                window,
            })
        };
        let all = kind(ALL, None)?;
        let near = match (types.iter().any(|name| name == NEAR), window) {
            (false, _) => None,
            (true, Some(_)) => Some(kind(NEAR, window)?),
            (true, None) => return Err(Error::Config("`sliding_window` is missing".into())),
        };
        let attention = types.iter().map(|name| match (name.as_str(), &near) {
            (ALL, _) => Ok(all.clone()),
            (NEAR, Some(near)) => Ok(near.clone()),
            (other, _) => Err(unknown_layer(other)),
        });
        let attention = attention.collect::<Result<_>>()?;

        if !sizes.heads.is_multiple_of(sizes.key_heads) || !sizes.head_dim.is_multiple_of(2) {
            let message = "`num_key_value_heads` does not divide `num_attention_heads`";
            return Err(Error::Config(message.into()));
        }
        let config = Self {
            attention,
            experts: settings.size("num_experts")?,
            inner: settings.size("moe_intermediate_size")?,
            choice: settings.size("router_hidden_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
