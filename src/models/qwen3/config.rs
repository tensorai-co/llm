use crate::{Error, Result, config::Settings};

pub(super) struct Config {
    pub vocabulary: usize,
    pub context: usize,
    pub layers: usize,
    pub hidden: usize,
    pub inner: usize,
    pub heads: usize,
    pub key_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_base: f32,
    /// Whether the embedding is also the head
    pub tied: bool,
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        settings.only("hidden_act", "silu")?;
        settings.only("attention_bias", false)?;
        settings.only("use_sliding_window", false)?;
        settings.ignore(&["sliding_window", "max_window_layers"]);
        let kinds: Option<Vec<String>> = settings.optional("layer_types")?;
        if let Some(kind) = kinds
            .iter()
            .flatten()
            .find(|kind| *kind != "full_attention")
        {
            let message = format!("the layer type `{kind}` is not supported");
            return Err(Error::Config(message));
        }
        let config = Self {
            vocabulary: settings.size("vocab_size")?,
            context: settings.size("max_position_embeddings")?,
            layers: settings.size("num_hidden_layers")?,
            hidden: settings.size("hidden_size")?,
            inner: settings.size("intermediate_size")?,
            heads: settings.size("num_attention_heads")?,
            key_heads: settings.size("num_key_value_heads")?,
            head_dim: settings.size("head_dim")?,
            eps: settings.required("rms_norm_eps")?,
            rope_base: settings.rope_base()?,
            tied: settings.optional("tie_word_embeddings")?.unwrap_or(false),
        };
        settings.finish()?;
        Ok(config)
    }
}
