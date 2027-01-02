use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes},
    layers::Rope,
    models::gemma4::{AttentionConfig, Kind, read_kinds, source},
};

pub(super) struct Config {
    pub sizes: Sizes,
    kinds: Vec<Kind>,
    /// The layers from this one on use the keys and values of an earlier one.
    first_shared: usize,
    sliding: AttentionConfig,
    full: AttentionConfig,
    /// Of each layer: values between the two layers of the feed-forward part
    pub inner: Vec<usize>,
    /// Of each layer: how large a part of these values is 0
    pub zeros: Vec<f64>,
    /// How many values each layer gets for each token, besides the result of the layer
    /// before
    pub extra: usize,
    /// How many streams there are
    pub streams: usize,
    /// Values between the two small layers next to attention
    pub rank: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        settings.default("tie_word_embeddings", true);
        let mut sizes = Sizes::read(&mut settings)?;
        // The tokens after these are for pictures and sound.
        let vocabulary = settings.size("vocab_size_per_layer_input")?;
        sizes.unused_rows = sizes.vocabulary.saturating_sub(vocabulary);
        sizes.vocabulary -= sizes.unused_rows;
        sizes.factors.embedding = (sizes.hidden as f32).sqrt();
        sizes.factors.limit = settings.optional("final_logit_softcapping")?;
        settings.only("hidden_activation", "gelu_pytorch_tanh")?;
        settings.only("attention_bias", false)?;
        settings.only("altup_active_idx", 0)?;
        settings.only("altup_correct_scale", true)?;
        // Only for training
        settings.ignore(&["altup_coef_clip"]);

        let (kinds, first_shared) = read_kinds(&mut settings, sizes.layers)?;
        let sources = (first_shared..sizes.layers).map(|index| source(&kinds, first_shared, index));
        sizes.together = sources.min().map(|first| first..sizes.layers);
        let [full_rope, near_rope] = Rope::read_both(&mut settings, &sizes, device)?;
        let sliding = AttentionConfig {
            heads: sizes.heads,
            key_heads: sizes.key_heads,
            head_dim: sizes.head_dim,
            rope: near_rope,
            window: Some(settings.size("sliding_window")?),
            values_are_keys: false,
        };
        let full = AttentionConfig {
            rope: full_rope,
            window: None,
            ..sliding.clone()
        };
        let config = Self {
            kinds,
            first_shared,
            sliding,
            full,
            inner: settings.required("intermediate_size")?,
            zeros: settings.required("activation_sparsity_pattern")?,
            extra: settings.size("hidden_size_per_layer_input")?,
            streams: settings.size("altup_num_inputs")?,
            rank: settings.size("laurel_rank")?,
            sizes,
        };
        let layers = config.sizes.layers;
        if config.inner.len() != layers || config.zeros.len() != layers {
            let message = "`intermediate_size` and `activation_sparsity_pattern` need one number \
                           for each layer";
            return Err(Error::Config(message.into()));
        }
        settings.finish()?;
        Ok(config)
    }

    /// The attention of a layer, and the layer whose keys and values it uses
    pub fn attention(&self, index: usize) -> (AttentionConfig, usize) {
        let attention = match self.kinds[index] {
            Kind::Sliding => &self.sliding,
            Kind::Full => &self.full,
        };
        let source = source(&self.kinds, self.first_shared, index);
        (attention.clone(), source)
    }
}
