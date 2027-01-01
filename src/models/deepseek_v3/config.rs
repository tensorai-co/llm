use nn::Device;

use crate::{
    Error, Result,
    config::{Norm, Settings, Sizes},
    layers::{ExpertsConfig, LatentAttentionConfig, Rope, RouterConfig, Shares, Total},
    weights::Weights,
};

/// The settings of DeepSeek V3.
pub(in crate::models) struct Config {
    pub sizes: Sizes,
    pub attention: LatentAttentionConfig,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
    /// The first layer with experts
    pub first: usize,
    pub experts: ExpertsConfig,
    /// How many layers come after the others, to guess several tokens at once
    guessing: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let config = Self::take(&mut settings, device)?;
        settings.finish()?;
        Ok(config)
    }

    /// The same for a model with more settings, which stay there.
    pub fn take(settings: &mut Settings, device: &Device) -> Result<Self> {
        let turning = settings.size("qk_rope_head_dim")?;
        settings.ignore(&["head_dim", "qk_head_dim"]);
        settings.default("head_dim", turning);
        settings.default("rope_interleave", true);
        let sizes = Sizes::read(settings)?;
        settings.only("num_key_value_heads", sizes.heads)?;
        settings.only("attention_bias", false)?;
        settings.only("hidden_act", "silu")?;
        settings.only("moe_layer_freq", 1)?;
        settings.only("norm_topk_prob", true)?;
        settings.only("scoring_func", "sigmoid")?;
        settings.only("topk_method", "noaux_tc")?;
        // Only for training
        settings.ignore(&["aux_loss_alpha", "ep_size", "pretraining_tp", "seq_aux"]);

        let attention = LatentAttentionConfig {
            hidden: sizes.hidden,
            heads: sizes.heads,
            compressed: settings.size("kv_lora_rank")?,
            compressed_queries: settings.optional("q_lora_rank")?,
            still: settings.size("qk_nope_head_dim")?,
            turning,
            value: settings.size("v_head_dim")?,
            apart: false,
            factors: [1.0; 2],
            gates: None,
            // Not the one from the settings
            norm: Norm {
                eps: 1e-6,
                ..sizes.norm
            },
            rope: Some(Rope::read(settings, &sizes, device)?),
        };
        let groups = [settings.size("n_group")?, settings.size("topk_group")?];
        let inner = settings.size("moe_intermediate_size")?;
        let shared: usize = settings.required("n_shared_experts")?;
        let router = RouterConfig {
            total: Some(Total {
                sum: settings.required("routed_scaling_factor")?,
                eps: 1e-20,
            }),
            together: false,
            prefers_early: false,
            groups: (groups[0] != groups[1]).then_some(groups),
        };
        let experts = ExpertsConfig {
            hidden: sizes.hidden,
            count: settings.size("n_routed_experts")?,
            per_token: settings.size("num_experts_per_tok")?,
            inner,
            shared: Some(shared * inner).filter(|&size| size > 0),
            shares: Shares::Router(router),
        };
        // Newer files name the kind of each layer.
        let first = match settings.optional::<Vec<String>>("mlp_layer_types")? {
            None => settings.required("first_k_dense_replace")?,
            Some(kinds) => {
                let first = kinds.iter().take_while(|&kind| kind == "dense").count();
                let rest = &kinds[first..];
                if kinds.len() != sizes.layers || rest.iter().any(|kind| kind != "sparse") {
                    let message = "only the first layers can be without experts";
                    return Err(Error::Config(message.into()));
                }
                settings.only("first_k_dense_replace", first)?;
                first
            }
        };
        Ok(Self {
            attention,
            inner: settings.size("intermediate_size")?,
            first,
            experts,
            guessing: settings.optional("num_nextn_predict_layers")?.unwrap_or(0),
            sizes,
        })
    }

    /// Nothing here uses the layers that guess several tokens at once.
    pub fn ignore_guessing(&self, weights: &Weights) {
        for index in 0..self.guessing {
            let index = self.sizes.layers + index;
            weights.ignore_parts(&[&format!("model.layers.{index}.")]);
        }
    }
}
