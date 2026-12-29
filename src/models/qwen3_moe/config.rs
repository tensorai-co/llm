use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, ExpertsConfig, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    pub experts: ExpertsConfig,
    /// Values between the two layers of the feed-forward part, if it has no experts
    pub inner: usize,
    /// The layers without experts
    pub plain_layers: Vec<usize>,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.no_sliding_window(sizes.layers)?;
        // Other names for what this type always does
        settings.only("use_qk_norm", true)?;
        settings.only("qkv_bias", false)?;
        if !settings.required::<bool>("norm_topk_prob")? {
            let message = "`norm_topk_prob` is false, which is not supported";
            return Err(Error::Config(message.into()));
        }
        // Every `step`th layer has experts, except those in the list.
        let step = settings.optional("decoder_sparse_step")?.unwrap_or(1_usize);
        let mut plain: Vec<_> = settings.optional("mlp_only_layers")?.unwrap_or_default();
        plain.extend((0..sizes.layers).filter(|index| !(index + 1).is_multiple_of(step)));
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                norm: Some(sizes.norm),
                ..AttentionConfig::new(&sizes, rope)
            },
            experts: ExpertsConfig::read(&mut settings, &sizes)?,
            inner: settings.size("intermediate_size")?,
            plain_layers: plain,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
