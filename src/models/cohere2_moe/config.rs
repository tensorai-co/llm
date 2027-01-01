use nn::Device;

use crate::{
    Error, Result,
    config::{Norm, Settings, Sizes},
    layers::{AttentionConfig, ExpertsConfig, Shares},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// Of each layer
    pub attention: Vec<AttentionConfig>,
    /// Which layers have experts
    pub has_experts: Vec<bool>,
    pub experts: ExpertsConfig,
    /// The size of the expert that every position uses, if there is one, and whether the result
    /// is the average of it and the others
    pub shared: Option<(usize, bool)>,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        settings.default("tie_word_embeddings", true);
        // Without the first of these, the model has the norms of Command A.
        let eps: Option<f32> = settings.optional("rms_norm_eps")?;
        let centered: Option<f32> = settings.optional("layer_norm_eps")?;
        settings.default("rms_norm_eps", eps.or(centered).unwrap_or(1e-5));
        let mut sizes = Sizes::read(&mut settings)?;
        if eps.is_none() {
            sizes.norm = Norm::layer(sizes.norm.eps);
        }
        sizes.factors.scores = settings.required("logit_scale")?;
        settings.only("hidden_act", "silu")?;
        settings.only("position_embedding_type", "rope_gptj")?;
        settings.only("rotary_pct", 1.0)?;
        settings.only("use_embedding_sharing", true)?;
        settings.only("use_gated_activation", true)?;
        settings.only("use_parallel_block", true)?;
        settings.only("use_parallel_embedding", false)?;
        settings.only("use_qk_norm", false)?;
        // `layer_types` says the same.
        settings.ignore(&["layer_switch", "order_of_interleaved_layers"]);
        // Each value turns together with the one next to it.
        settings.default("rope_interleave", true);

        let first: usize = settings.optional("first_k_dense_replace")?.unwrap_or(0);
        let has_experts = settings.expert_layers(sizes.layers)?;
        let has_experts: Vec<_> =
            has_experts.unwrap_or_else(|| (0..sizes.layers).map(|layer| layer >= first).collect());
        let pattern: Option<usize> = settings.optional("prefix_dense_sliding_window_pattern")?;
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let change = |attention: AttentionConfig| AttentionConfig {
            bias,
            output_bias: bias,
            ..attention
        };
        let mut attention = AttentionConfig::of_layers(&mut settings, &sizes, device, change)?;
        // Layers that see all positions do not know where they are, except for the first ones,
        // which have no experts.
        for (layer, has_experts) in attention.iter_mut().zip(&has_experts) {
            let is_first = !has_experts && pattern.unwrap_or(1) == 1;
            if layer.window.is_none() && !is_first {
                layer.rope = None;
            }
        }

        let is_normalized = settings.optional("norm_topk_prob")?.unwrap_or(true);
        let kind: Option<String> = settings.optional("expert_selection_fn")?;
        let shares = match kind.as_deref() {
            None | Some("softmax") => Shares::Chosen,
            Some("sigmoid") => Shares::Each { is_normalized },
            Some(other) => {
                let message = format!("`expert_selection_fn` cannot be \"{other}\"");
                return Err(Error::Config(message));
            }
        };
        let strategy: Option<String> = settings.optional("shared_expert_combination_strategy")?;
        let is_average = match strategy.as_deref() {
            None | Some("average") => true,
            Some("sum") => false,
            Some(other) => {
                let message = format!("`shared_expert_combination_strategy` cannot be \"{other}\"");
                return Err(Error::Config(message));
            }
        };
        let inner = settings.size("intermediate_size")?;
        let shared: usize = settings.optional("num_shared_experts")?.unwrap_or(0);
        let dense: Option<usize> = settings.optional("prefix_dense_intermediate_size")?;
        let config = Self {
            attention,
            has_experts,
            experts: ExpertsConfig {
                hidden: sizes.hidden,
                count: settings.size("num_experts")?,
                per_token: settings.size("num_experts_per_tok")?,
                inner,
                shared: None,
                shares,
            },
            shared: (shared > 0).then_some((shared * inner, is_average)),
            inner: dense.unwrap_or(inner),
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
