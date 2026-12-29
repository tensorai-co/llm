use std::path::Path;

use nn::{DType, Device, Embedding, Linear, Pages, RmsNorm, Tensor, add};

use crate::{Error, Result, config::Sizes, models, weights::Weights};

/// How a layer looks at other positions.
pub(crate) trait Mixer: Send + Sync {
    /// Reads and extends `cache`.
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor>;

    /// An empty cache with room for `positions`.
    fn cache(&self, positions: usize) -> nn::Result<LayerCache>;
}

/// What a layer does with each position on its own.
pub(crate) trait FeedForward: Send + Sync {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor>;
}

/// The two parts of a layer that differ between models.
pub(crate) type Parts = (Box<dyn Mixer>, Box<dyn FeedForward>);

struct Layer {
    mixer_norm: RmsNorm,
    mixer: Box<dyn Mixer>,
    feed_forward_norm: RmsNorm,
    feed_forward: Box<dyn FeedForward>,
}

impl Layer {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let y = self.mixer_norm.forward(x)?;
        let x = add(x, &self.mixer.forward(&y, pages, cache)?)?;
        let y = self.feed_forward_norm.forward(&x)?;
        add(&x, &self.feed_forward.forward(&y)?)
    }
}

/// What one layer remembers about earlier positions.
#[derive(Debug)]
pub(crate) struct LayerCache {
    /// `[1, heads, positions, head_dim]`
    pub keys: Tensor,
    /// `[1, heads, positions, head_dim]`
    pub values: Tensor,
}

/// What a [`Decoder`] remembers about the tokens it has seen.
///
/// Several sequences can share one cache. [`nn::Pages`] says which part belongs
/// to which sequence.
#[derive(Debug)]
pub struct Cache {
    layers: Vec<LayerCache>,
    positions: usize,
}

impl Cache {
    /// How many positions fit, for all sequences together.
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// How many pages of `length` positions a cache of this kind can have in this
    /// many bytes.
    pub(crate) fn pages_in(&self, bytes: usize, length: usize) -> usize {
        let tensors = self.layers.iter().flat_map(|l| [&l.keys, &l.values]);
        let position = |x: &Tensor| x.len() * x.dtype().size() / self.positions;
        let all: usize = tensors.clone().map(position).sum();
        // `nn` keeps large blocks in sizes that are 16 to a power of two. This finds
        // the largest cache that wastes nothing.
        let round = |bytes: usize| bytes - bytes % (bytes.next_power_of_two() / 16).max(512);
        let fits = |x: &Tensor| round(bytes / all * position(x)) / position(x);
        tensors.map(fits).min().unwrap_or(0) / length
    }
}

/// How to open a model. Start with [`Decoder::options`].
#[derive(Debug, Clone)]
pub struct Options {
    device: Device,
    dtype: DType,
    #[cfg(feature = "hf")]
    hf: hf::Options,
}

impl Options {
    /// Where to run. The default is [`Device::best`].
    pub fn device(mut self, device: &Device) -> Self {
        self.device = device.clone();
        self
    }

    /// The type to calculate in. The default is `BF16`, which most models are
    /// made for. `F32` is slower, needs twice the memory and is more exact.
    pub fn dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }

    /// Settings for downloads, such as the folder of the cache.
    #[cfg(feature = "hf")]
    #[cfg_attr(docsrs, doc(cfg(feature = "hf")))]
    pub fn hf(mut self, options: hf::Options) -> Self {
        self.hf = options;
        self
    }

    /// Opens a folder with `config.json` and safetensors files.
    pub fn open(&self, folder: impl AsRef<Path>) -> Result<Decoder> {
        self.check()?;
        models::open(folder.as_ref(), self.dtype, &self.device)
    }

    /// See [`Decoder::from_hf`].
    #[cfg(feature = "hf")]
    #[cfg_attr(docsrs, doc(cfg(feature = "hf")))]
    pub fn from_hf(&self, name: &str) -> Result<Decoder> {
        self.open(self.fetch(name)?)
    }

    /// Downloads a model if necessary, and returns its folder.
    #[cfg(feature = "hf")]
    pub(crate) fn fetch(&self, name: &str) -> Result<std::path::PathBuf> {
        self.check()?;
        models::fetch(name, &self.hf)
    }

    fn check(&self) -> Result<()> {
        if self.dtype.is_float() {
            return Ok(());
        }
        let dtype = self.dtype;
        Err(Error::Input(format!("a model cannot run in {dtype}")))
    }
}

/// A model that turns tokens into scores for the next token.
///
/// This is the lowest level of `llm`. It runs one step for any number of
/// sequences. Choosing tokens and handing out cache pages is up to the caller.
pub struct Decoder {
    embedding: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    head: Linear,
    device: Device,
    vocabulary: usize,
    context: usize,
}

impl Decoder {
    /// Opens a model on the best device.
    pub fn open(folder: impl AsRef<Path>) -> Result<Self> {
        Self::options().open(folder)
    }

    /// Opens a model from Hugging Face, such as `Qwen/Qwen3-0.6B`. It is
    /// downloaded if it is not in the cache.
    ///
    /// Without a version, a model in [`MODELS`](crate::MODELS) is opened exactly
    /// as it was compared, and any other model in its newest version. `@` chooses
    /// another version, such as `Qwen/Qwen3-0.6B@main`.
    ///
    /// Before it gets the weights, it checks that there is code for the model.
    #[cfg(feature = "hf")]
    #[cfg_attr(docsrs, doc(cfg(feature = "hf")))]
    pub fn from_hf(name: &str) -> Result<Self> {
        Self::options().from_hf(name)
    }

    /// Chooses a device or a type before opening.
    pub fn options() -> Options {
        Options {
            device: Device::best(),
            dtype: DType::BF16,
            #[cfg(feature = "hf")]
            hf: hf::options(),
        }
    }

    /// Puts a model together. `parts` gives the two parts of layer number
    /// `index`, whose weights start with `name`.
    ///
    /// The names of the other weights are the same in all models so far.
    pub(crate) fn build(
        sizes: &Sizes,
        weights: &Weights,
        parts: impl Fn(usize, &str) -> Result<Parts>,
    ) -> Result<Self> {
        let table = [sizes.vocabulary, sizes.hidden];
        let embedding = weights.tensor("model.embed_tokens.weight", &table)?;
        let head = if sizes.tied {
            // Some files have a second copy.
            weights.ignore("lm_head.weight");
            embedding.clone()
        } else {
            weights.tensor("lm_head.weight", &table)?
        };
        let norm = |name: &str| weights.rms_norm(name, sizes.hidden, sizes.eps);
        let layer = |index| {
            let name = format!("model.layers.{index}");
            let (mixer, feed_forward) = parts(index, &name)?;
            Ok(Layer {
                mixer_norm: norm(&format!("{name}.input_layernorm"))?,
                mixer,
                feed_forward_norm: norm(&format!("{name}.post_attention_layernorm"))?,
                feed_forward,
            })
        };
        Ok(Self {
            embedding: Embedding::new(embedding),
            layers: (0..sizes.layers).map(layer).collect::<Result<_>>()?,
            norm: norm("model.norm")?,
            head: Linear::new(head, None),
            device: weights.device().clone(),
            vocabulary: sizes.vocabulary,
            context: sizes.context,
        })
    }

    /// Where the model runs.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// How many different tokens there are.
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// The most tokens in one sequence that the model was made for.
    pub fn context(&self) -> usize {
        self.context
    }

    /// An empty cache with room for `positions`, for all sequences together.
    pub fn cache(&self, positions: usize) -> Result<Cache> {
        let layers: nn::Result<_> = self
            .layers
            .iter()
            .map(|l| l.mixer.cache(positions))
            .collect();
        Ok(Cache {
            layers: layers?,
            positions,
        })
    }

    /// Runs the new tokens of all sequences through the model.
    ///
    /// `tokens` is `I32` and holds the new tokens of each sequence, one sequence
    /// after the other, as described by `pages`. Each token has to be below
    /// [`vocabulary`](Self::vocabulary). The CPU checks this, GPUs do not.
    ///
    /// The result has one row for each token, which [`scores`](Self::scores)
    /// turns into scores. On GPUs, this does not wait for the result.
    pub fn forward(&self, tokens: &Tensor, pages: &Pages, cache: &Cache) -> Result<Tensor> {
        if tokens.shape() != pages.positions().shape() {
            return Err(Error::Input(format!(
                "the pages have {} new positions, but the tokens have the shape {:?}",
                pages.positions().len(),
                tokens.shape()
            )));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(Error::Input("the cache is from another model".into()));
        }
        let mut x = self.embedding.forward(tokens)?;
        for (layer, cache) in self.layers.iter().zip(&cache.layers) {
            x = layer.forward(&x, pages, cache)?;
        }
        Ok(self.norm.forward(&x)?)
    }

    /// How likely each token is to come next, as `[rows, vocabulary]`. Higher is
    /// more likely.
    ///
    /// To save time, pass only the rows you need. [`nn::embedding`] picks them.
    #[doc(alias = "logits")]
    pub fn scores(&self, rows: &Tensor) -> Result<Tensor> {
        Ok(self.head.forward(rows)?)
    }
}

impl std::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decoder")
            .field("device", &self.device)
            .field("layers", &self.layers.len())
            .field("vocabulary", &self.vocabulary)
            .field("context", &self.context)
            .finish_non_exhaustive()
    }
}
