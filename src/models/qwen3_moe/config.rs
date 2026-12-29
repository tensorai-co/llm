use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// How many experts there are
    pub experts: usize,
    pub experts_per_token: usize,
    /// Values between the two layers of an expert
    pub expert_inner: usize,
    /// The same for layers without experts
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
        if !settings.required::<bool>("norm_topk_prob")? {
            let message = "`norm_topk_prob` is false, which is not supported";
            return Err(Error::Config(message.into()));
        }
        // Every `step`th layer has experts, except those in the list.
        let step = settings.optional("decoder_sparse_step")?.unwrap_or(1_usize);
        let mut plain: Vec<_> = settings.optional("mlp_only_layers")?.unwrap_or_default();
        plain.extend((0..sizes.layers).filter(|index| !(index + 1).is_multiple_of(step)));
        // Transformers has changed the name.
        let experts = match settings.optional("num_local_experts")? {
            Some(experts) => experts,
            None => settings.size("num_experts")?,
        };
        let config = Self {
            attention: AttentionConfig {
                bias: settings.optional("attention_bias")?.unwrap_or(false),
                norm_eps: Some(sizes.eps),
                ..AttentionConfig::new(&sizes, rope)
            },
            experts,
            experts_per_token: settings.size("num_experts_per_tok")?,
            expert_inner: settings.size("moe_intermediate_size")?,
            inner: settings.size("intermediate_size")?,
            plain_layers: plain,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
