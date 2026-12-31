use nn::Device;

use super::attention::DifferentialConfig;
use crate::{
    Error, Result,
    config::{Settings, Sizes},
    layers::Rope,
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: DifferentialConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "poly_norm")?;
        settings.only("use_bias", false)?;
        settings.only("absolute_position_embedding", false)?;
        settings.no_sliding_window(sizes.layers)?;
        // Each head for noise has a key head for itself.
        settings.only("k_ratio", 1)?;
        // How their code calculates, and settings for training
        settings.ignore(&["bfloat16", "expanded", "fused_rope", "load_pretrained"]);
        settings.ignore(&["loss_reduction", "tensor_parallel"]);
        // The first version has as many heads for noise as others.
        let groups = settings.optional("num_noise_heads")?;
        let groups: usize = groups.unwrap_or(sizes.heads / 2);
        if groups == 0 || !sizes.heads.is_multiple_of(groups) || sizes.key_heads != 2 * groups {
            let message = "`num_attention_heads` and `num_key_value_heads` do not fit together";
            return Err(Error::Config(message.into()));
        }
        let config = Self {
            attention: DifferentialConfig {
                hidden: sizes.hidden,
                groups,
                queries: sizes.heads / groups - 1,
                head_dim: sizes.head_dim,
                rope: Rope::read(&mut settings, &sizes, device)?,
                eps: settings.optional("attn_rms_norm_eps")?.unwrap_or(1e-5),
            },
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
