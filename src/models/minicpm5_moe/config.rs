use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, ExpertsConfig, Gates, Rope, RouterConfig, Shares, Total},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
    /// Which layers have experts
    pub has_experts: Vec<bool>,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "silu")?;
        settings.only("use_gated_attention", true)?;
        settings.only("norm_topk_prob", true)?;
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let attention = AttentionConfig {
            bias,
            output_bias: bias,
            gates: Some(Gates::Queries),
            ..AttentionConfig::new(&sizes, Rope::read(&mut settings, &sizes, device)?)
        };

        let first = settings.optional("first_k_dense_replace")?.unwrap_or(1);
        let types: Option<Vec<String>> = settings.optional("mlp_layer_types")?;
        let has_experts: Vec<_> = match types {
            None => (0..sizes.layers).map(|index| index >= first).collect(),
            Some(types) => {
                let kinds = types.iter().map(|kind| match kind.as_str() {
                    "sparse" => Ok(true),
                    "dense" => Ok(false),
                    other => Err(unknown_layer(other)),
                });
                kinds.collect::<Result<_>>()?
            }
        };
        if has_experts.len() != sizes.layers {
            let message = "`mlp_layer_types` has another number of layers";
            return Err(Error::Config(message.into()));
        }
        let mut group = |name| settings.optional(name).map(|size| size.unwrap_or(1_usize));
        let groups = [group("n_group")?, group("topk_group")?];
        let inner = settings.size("moe_intermediate_size")?;
        let shared = settings.optional("n_shared_experts")?.unwrap_or(1);
        let router = RouterConfig {
            total: Some(Total {
                sum: settings.required("routed_scaling_factor")?,
                eps: 1e-20,
            }),
            together: false,
            prefers_early: false,
            groups: (groups[0] != groups[1]).then_some(groups),
        };
        let config = Self {
            attention,
            inner: settings.size("intermediate_size")?,
            has_experts,
            experts: ExpertsConfig {
                hidden: sizes.hidden,
                count: settings.size("n_routed_experts")?,
                per_token: settings.size("num_experts_per_tok")?,
                inner,
                shared: Some(shared * inner).filter(|&size| size > 0),
                shares: Shares::Router(router),
            },
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
