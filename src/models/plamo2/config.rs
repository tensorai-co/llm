use nn::Device;

use super::mamba::MambaConfig;
use crate::{
    Result,
    config::{Norm, Settings, Sizes},
    layers::{AttentionConfig, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// Of each layer, or `None` for a state space model
    pub attention: Vec<Option<AttentionConfig>>,
    pub mamba: MambaConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        settings.rename("hidden_size_per_head", "head_dim");
        settings.rename("rope_local_theta", "rope_local_base_freq");
        // What their code does without these settings
        settings.default("rope_theta", 10_000.0);
        settings.default("rope_local_base_freq", 10_000.0);
        settings.default("tie_word_embeddings", true);
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.norm.offset = 1.0;
        settings.only("mamba_enabled", true)?;
        for name in ["n_expert", "image_feature_size"] {
            settings.no_value(name)?;
        }
        settings.ignore(&[
            // The same as `attention_window_size`
            "sliding_window",
            // How their code calculates
            "eval_attention_n_bit",
            "eval_mlp_n_bit",
            "fp8_accum_dtype",
            "linear_type",
            "mamba_chunk_size",
            "use_predefined_initial_state",
            // For versions with experts or pictures, which are not public
            "capacity_factor",
            "expert_dropout",
            "group_size",
            "image_proj_type",
        ]);

        let [full, near] = Rope::read_both(&mut settings, &sizes, device)?;
        let attention = |rope| AttentionConfig {
            // This does not follow the settings.
            norm: Some(Norm::rms(1e-6)),
            head_weights: true,
            ..AttentionConfig::new(&sizes, rope)
        };
        // Each position also sees itself.
        let window = settings.size("attention_window_size")? + 1;
        let (full, near) = (attention(full), attention(near));
        let near = AttentionConfig {
            window: Some(window),
            ..near
        };
        let all: Vec<usize> = settings.optional("full_attention_idx")?.unwrap_or_default();
        let step = settings.size("mamba_step")?;
        let kind = |index: usize| {
            let has_attention = if sizes.layers <= step / 2 {
                index + 1 == sizes.layers
            } else {
                index % step == step / 2
            };
            let kind = if all.contains(&index) { &full } else { &near };
            has_attention.then(|| kind.clone())
        };
        let config = Self {
            attention: (0..sizes.layers).map(kind).collect(),
            mamba: MambaConfig {
                hidden: sizes.hidden,
                heads: settings.size("mamba_num_heads")?,
                head_dim: sizes.head_dim,
                state: settings.size("mamba_d_state")?,
                window: settings.size("mamba_d_conv")?,
                eps: sizes.norm.eps,
            },
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
