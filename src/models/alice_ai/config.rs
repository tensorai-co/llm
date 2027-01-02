use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{
        AttentionConfig, DeltaConfig, ExpertsConfig, Fading, Gates, Rope, RouterConfig, Shares,
        Total,
    },
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    pub linear: DeltaConfig,
    /// Which layers have linear attention
    pub is_linear: Vec<bool>,
    /// How many layers add up their results, before the next ones start anew
    pub block: usize,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        // The files have how far each weight of a norm is from 1.
        sizes.norm.offset = 1.0;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("kda_allow_negative_eigenvalues", false)?;
        settings.only("router_bias_correction", true)?;
        settings.only("router_score_function", "sigmoid")?;
        settings.ignore(&[
            "mtp_num_hidden_layers",
            // One for each of queries, keys and values
            "number_of_conv_states",
            "output_router_logits",
        ]);

        let heads = settings.size("linear_num_key_heads")?;
        let head_dim = settings.size("linear_key_head_dim")?;
        settings.only("linear_num_value_heads", heads)?;
        settings.only("linear_value_head_dim", head_dim)?;
        let types = settings.layer_types(sizes.layers)?;
        let types = types.ok_or_else(|| Error::Config("`layer_types` is missing".into()))?;
        let is_linear = types.iter().map(|kind| match kind.as_str() {
            "linear_attention" => Ok(true),
            "full_attention" => Ok(false),
            other => Err(unknown_layer(other)),
        });
        let config = Self {
            attention: AttentionConfig {
                norm: Some(sizes.norm),
                gates: Some(Gates::Queries),
                ..AttentionConfig::new(&sizes, rope)
            },
            linear: DeltaConfig {
                hidden: sizes.hidden,
                heads,
                head_dim,
                window: settings.size("linear_conv_kernel_dim")?,
                fading: Fading::Open,
                between: Some(head_dim),
                gates_between: Some(head_dim),
                writes: false,
                eps: sizes.norm.eps,
            },
            is_linear: is_linear.collect::<Result<_>>()?,
            block: settings.size("block_attn_res_block_size")?,
            experts: ExpertsConfig {
                shares: Shares::Router(RouterConfig {
                    total: Some(Total {
                        sum: 1.0,
                        eps: 1e-20,
                    }),
                    together: false,
                    prefers_early: false,
                    groups: None,
                }),
                ..ExpertsConfig::read(&mut settings, &sizes)?
            },
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
