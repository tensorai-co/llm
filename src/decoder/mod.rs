mod cache;
mod layer;
mod placement;
mod step;

use std::{
    cell::{OnceCell, RefCell},
    path::Path,
};

use nn::{DType, Device, Embedding, Linear, Pages, Tensor, affine, mul, rms_norm, tanh};

use crate::{
    Error, Result, catalog,
    config::{Factors, Sizes},
    image::{Cut, Patches},
    models,
    weights::Weights,
};

pub use self::cache::Cache;
pub(crate) use self::{
    cache::{LayerCache, Per, Room},
    layer::{
        AFTER, AnyNorm, BEFORE, Common, Extra, FeedForward, GatedNorm, GroupNorm, Layer, Mixer,
        NormNames, Parts, Seen, Vision, times,
    },
    placement::{PLENTY, place},
    step::{Step, Sum},
};
use placement::{Run, runs};

/// All numbers below this
fn all(count: usize) -> Vec<i32> {
    (0..count as i32).collect()
}

/// How to open a model. Start with [`Decoder::options`].
#[derive(Debug, Clone)]
pub struct Options {
    devices: Vec<Device>,
    dtype: DType,
}

impl Options {
    /// Where to run. The default is [`Device::best`].
    pub fn device(mut self, device: &Device) -> Self {
        self.devices = vec![device.clone()];
        self
    }

    /// Several devices for one model, such as one that is too large for a single GPU. Each of
    /// them gets some of the layers, as many as its free memory has room for. They work one
    /// after the other, so this is not faster than one device with enough memory.
    ///
    /// The first one is the [main device](Decoder::device). A few models run only there.
    #[doc(alias = "pipeline_parallel")]
    pub fn devices(mut self, devices: &[Device]) -> Self {
        self.devices = devices.to_vec();
        self
    }

    /// The type to calculate in. The default is `BF16`, which most models are
    /// made for. `F32` is slower, needs twice the memory and is more exact.
    pub fn dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }

    /// See [`Decoder::open`].
    pub fn open(&self, name: &str) -> Result<Decoder> {
        let (_, files) = catalog::files(name)?;
        self.open_files(files.folder, files.weights.as_deref())
    }

    /// Opens a folder with `config.json` and safetensors files. The weights can also come
    /// from a GGUF file. This is for tests, and for models that are not in the list yet.
    #[doc(hidden)]
    pub fn open_files(&self, folder: impl AsRef<Path>, weights: Option<&Path>) -> Result<Decoder> {
        self.check()?;
        models::open(folder.as_ref(), weights, self.dtype, &self.devices)
    }

    fn check(&self) -> Result<()> {
        if self.devices.is_empty() {
            return Err(Error::Input("there is no device to run on".into()));
        }
        for (index, device) in self.devices.iter().enumerate() {
            if self.devices[..index].contains(device) {
                return Err(Error::Input(format!("{device} is there twice")));
            }
            if device.kind() != self.devices[0].kind() {
                let message = "a model cannot be on GPUs and the CPU at the same time";
                return Err(Error::Input(message.into()));
            }
        }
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
    /// For a norm without weights that each row of the embedding goes through
    row_norm: Option<f32>,
    extra: Option<Box<dyn Extra>>,
    layers: Vec<Box<dyn Layer>>,
    norm: AnyNorm,
    head: Linear,
    factors: Factors,
    /// One more factor for the score of each token
    score_factors: Option<Tensor>,
    /// The first one has everything besides the layers.
    devices: Vec<Device>,
    /// Which layers are on which device
    runs: Vec<Run>,
    vocabulary: usize,
    /// See [`start`](Self::start)
    start: usize,
    /// See [`reads_ahead`](Self::reads_ahead)
    reads_ahead: bool,
    context: usize,
    vision: Option<(Cut, Box<dyn Vision>)>,
}

impl Decoder {
    /// Opens a model by its name in the [list](crate::catalog), such as `qwen3.5:4b`. It has
    /// to be on this computer: [`llm::download`](crate::download) gets it.
    pub fn open(name: &str) -> Result<Self> {
        Self::options().open(name)
    }

    /// Chooses a device or a type before opening.
    pub fn options() -> Options {
        Options {
            devices: vec![Device::best()],
            dtype: DType::BF16,
        }
    }

    /// Puts a model together. `parts` gives the two parts of layer number
    /// `index`, whose weights start with `name`.
    pub(crate) fn build(
        sizes: &Sizes,
        weights: &Weights,
        parts: impl Fn(usize, &str) -> Result<Parts>,
    ) -> Result<Self> {
        Self::build_layers(sizes, weights, |index, name| {
            let parts = parts(index, name)?;
            Ok(Box::new(Common::open(
                weights, name, sizes, &BEFORE, parts,
            )?))
        })
    }

    /// The same for models with layers of another shape.
    pub(crate) fn build_layers(
        sizes: &Sizes,
        weights: &Weights,
        layer: impl Fn(usize, &str) -> Result<Box<dyn Layer>>,
    ) -> Result<Self> {
        const TABLE: &str = "model.embed_tokens";
        let hidden = sizes.hidden;
        // GGUF files can have fewer rows, without those for pictures.
        let rows = weights.rows_of_gguf(TABLE);
        let vocabulary = rows.map_or(sizes.vocabulary, |rows| rows.min(sizes.vocabulary));
        let table = [vocabulary, hidden];
        let (embedding, same) = weights.embedding(TABLE, table, sizes.unused_rows)?;
        let head = if sizes.tied {
            // Some files have a second copy.
            weights.ignore("lm_head.weight");
            same
        } else if sizes.unused_scores > 0 {
            weights.embedding("lm_head", table, sizes.unused_scores)?.1
        } else if sizes.even_head {
            weights.even_columns("lm_head", vocabulary, hidden)?
        } else {
            let has_bias = weights.has("lm_head.bias");
            weights.linear("lm_head", vocabulary, hidden, has_bias)?
        };
        let norm = match sizes.has_last_norm {
            true => weights.norm("model.norm", sizes.hidden, sizes.norm)?,
            false => AnyNorm::Nothing,
        };
        // All that comes before is there already, so its memory is not free anymore.
        let mut places = weights.spread(sizes.layers, sizes.together.as_ref())?;
        let mut layers = Vec::with_capacity(sizes.layers);
        for (index, place) in places.iter_mut().enumerate() {
            weights.go_to(*place);
            layers.push(layer(index, &format!("model.layers.{index}"))?);
            // Some models have opened their layers before, and know better.
            *place = weights.device_number();
        }
        weights.go_to(0);
        Ok(Self {
            embedding,
            row_norm: sizes.even_rows.then_some(sizes.norm.eps),
            extra: None,
            layers,
            norm,
            head,
            factors: sizes.factors,
            score_factors: None,
            devices: weights.devices().to_vec(),
            runs: runs(&places),
            vocabulary,
            start: 0,
            reads_ahead: false,
            context: sizes.context,
            vision: None,
        })
    }

    /// Adds something that all layers get.
    pub(crate) fn with_extra(mut self, extra: impl Extra + 'static) -> Self {
        self.extra = Some(Box::new(extra));
        self
    }

    /// Multiplies the scores of each token with a number of its own.
    pub(crate) fn with_score_factors(mut self, factors: &[f32]) -> Result<Self> {
        let factors = Tensor::from_slice(factors, [factors.len()], self.device())?;
        self.score_factors = Some(factors);
        Ok(self)
    }

    /// Adds learned vectors that come before each text, as `[count, hidden]`. They become rows of
    /// the embedding, after those of all other tokens. `is_tied` says whether the embedding is
    /// also the head.
    pub(crate) fn with_start(mut self, vectors: &Tensor, is_tied: bool) -> Result<Self> {
        let &[count, hidden] = vectors.shape() else {
            unreachable!("`vectors` has two dimensions");
        };
        let old = Tensor::from_slice(&all(self.vocabulary), [self.vocabulary], self.device())?;
        let old = self.embedding.forward(&old)?;
        let table = Tensor::zeros(
            [self.vocabulary + count, hidden],
            old.dtype(),
            self.device(),
        )?;
        table.slice(0, 0..self.vocabulary)?.copy_from(&old)?;
        let new = table.slice(0, self.vocabulary..self.vocabulary + count)?;
        new.copy_from(&vectors.cast(old.dtype())?)?;
        if is_tied {
            self.head = Linear::new(table.slice(0, 0..self.vocabulary)?, None);
        }
        self.embedding = Embedding::new(table);
        self.start = count;
        Ok(self)
    }

    /// For models where a prompt sees itself in both directions.
    pub(crate) fn that_reads_ahead(mut self) -> Self {
        self.reads_ahead = true;
        self
    }

    /// Adds the part that looks at pictures.
    pub(crate) fn with_vision(mut self, cut: Cut, vision: Box<dyn Vision>) -> Self {
        self.vision = Some((cut, vision));
        self
    }

    /// How it wants pictures, if it can read them.
    pub(crate) fn cut(&self) -> Option<Cut> {
        self.vision.as_ref().map(|(cut, _)| *cut)
    }

    /// Turns a picture into one vector for each group of patches.
    pub(crate) fn look(&self, patches: &Patches) -> Result<Tensor> {
        let missing = || Error::Input("the model cannot read pictures".into());
        let (_, vision) = self.vision.as_ref().ok_or_else(missing)?;
        Ok(vision.forward(patches)?)
    }

    /// Where the model runs. With several devices, this is the main one: tokens, pages and
    /// pictures have to be there, and the results are, too.
    pub fn device(&self) -> &Device {
        &self.devices[0]
    }

    /// All devices that have a part of the model, and the main one first
    pub fn devices(&self) -> Vec<&Device> {
        let is_used = |index: usize| index == 0 || self.runs.iter().any(|run| run.device == index);
        let used = (0..self.devices.len()).filter(|&index| is_used(index));
        used.map(|index| &self.devices[index]).collect()
    }

    /// How many different tokens there are.
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// Tokens that have to come before every text, for models that have learned vectors there.
    /// Most have none. They are above [`vocabulary`](Self::vocabulary), so no text has them, and
    /// they never come next. [`Engine`](crate::Engine) adds them on its own.
    pub fn start(&self) -> std::ops::Range<u32> {
        let first = self.vocabulary as u32;
        first..first + self.start as u32
    }

    /// Whether the model was made for prompts that see themselves in both directions. Most were
    /// not. [`forward_ahead`](Self::forward_ahead) reads these, and [`Engine`](crate::Engine)
    /// uses it on its own.
    pub fn reads_ahead(&self) -> bool {
        self.reads_ahead
    }

    /// The most tokens in one sequence that the model was made for.
    pub fn context(&self) -> usize {
        self.context
    }

    /// An empty cache with room for `positions`, for all sequences together, and for
    /// this many `sequences`.
    ///
    /// Some layers keep a state of a fixed size for each sequence instead of
    /// something for each position. [`nn::Sequence::state`] says which one.
    pub fn cache(&self, positions: usize, sequences: usize) -> Result<Cache> {
        let room = Room {
            positions,
            sequences,
        };
        let layers = self.layers.iter().map(|layer| layer.cache(room));
        Ok(Cache {
            layers: layers.collect::<nn::Result<_>>()?,
            room,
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
        self.forward_with(tokens, None, pages, cache, false)
    }

    /// The same, where each position also sees the later ones of its sequence in this step. Each
    /// prompt has to be in one step as a whole, and everything after it comes one token at a
    /// time. Only for models that [read ahead](Self::reads_ahead).
    pub fn forward_ahead(&self, tokens: &Tensor, pages: &Pages, cache: &Cache) -> Result<Tensor> {
        if !self.reads_ahead {
            let message = "the model was not made to read ahead";
            return Err(Error::Input(message.into()));
        }
        self.forward_with(tokens, None, pages, cache, true)
    }

    /// The same, where some tokens stand for parts of pictures.
    pub(crate) fn forward_with(
        &self,
        tokens: &Tensor,
        seen: Option<&Seen>,
        pages: &Pages,
        cache: &Cache,
        ahead: bool,
    ) -> Result<Tensor> {
        if tokens.shape() != pages.slots().shape() {
            return Err(Error::Input(format!(
                "the pages have {} new positions, but the tokens have the shape {:?}",
                pages.slots().len(),
                tokens.shape()
            )));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(Error::Input("the cache is from another model".into()));
        }
        let mut x = self.embedding.forward(tokens)?;
        if let Some(eps) = self.row_norm {
            x = rms_norm(&x, None, eps)?;
        }
        let x = times(x, self.factors.embedding)?;
        let mut tokens = tokens.clone();
        if let Some(Seen { rows, vectors }) = seen {
            x.index_copy(0, rows, &vectors.cast(x.dtype())?)?;
            let extra = self.extra.as_ref();
            if extra.is_some_and(|extra| !extra.sees_pictures()) {
                let empty = Tensor::zeros(tokens.shape(), tokens.dtype(), self.device())?;
                empty.copy_from(&tokens)?;
                let zeros = Tensor::zeros(rows.shape(), tokens.dtype(), self.device())?;
                empty.index_copy(0, rows, &zeros)?;
                tokens = empty;
            }
        }
        let extra = self.extra.as_ref();
        let extra = extra.map(|extra| extra.forward(&tokens, &x));
        let extra = extra.transpose()?;
        // What the layers on other devices need there
        let there: Vec<_> = self.devices.iter().map(|_| OnceCell::new()).collect();
        let mut x = Sum::from(x);
        let mut left: Option<Tensor> = None;
        for run in &self.runs {
            let device = &self.devices[run.device];
            let (pages, extra) = if run.device == 0 {
                (pages, extra.as_ref())
            } else {
                if there[run.device].get().is_none() {
                    let extra = extra.as_ref().map(|extra| extra.to_device(device));
                    let both = (pages.to_device(device)?, extra.transpose()?);
                    there[run.device].get_or_init(|| both);
                }
                let (pages, extra) = there[run.device].get().expect("it was just set");
                (pages, extra.as_ref())
            };
            x = x.moved_to(device)?;
            left = left.map(|left| left.to_device(device)).transpose()?;
            let step = Step {
                pages,
                caches: &cache.layers,
                extra,
                left: RefCell::new(left.take()),
                ahead,
                several: OnceCell::new(),
            };
            for index in run.layers.clone() {
                x = self.layers[index].forward(x, index, &step)?;
            }
            left = step.left.into_inner();
        }
        Ok(self.norm.sum(x.moved_to(self.device())?)?.1)
    }

    /// How likely each token is to come next, as `[rows, vocabulary]`. Higher is
    /// more likely.
    ///
    /// To save time, pass only the rows you need. [`nn::embedding`] picks them.
    #[doc(alias = "logits")]
    pub fn scores(&self, rows: &Tensor) -> Result<Tensor> {
        let mut scores = times(self.head.forward(rows)?, self.factors.scores)?;
        if let Some(factors) = &self.score_factors {
            scores = mul(&scores.cast(DType::F32)?, factors)?;
        }
        let Some(limit) = self.factors.limit else {
            return Ok(scores);
        };
        // The largest scores get close to each other, which needs more digits.
        let small = affine(&scores.cast(DType::F32)?, 1.0 / limit, 0.0)?;
        Ok(affine(&tanh(&small)?, limit, 0.0)?)
    }
}

impl std::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decoder")
            .field("devices", &self.devices())
            .field("layers", &self.layers.len())
            .field("vocabulary", &self.vocabulary)
            .field("context", &self.context)
            .finish_non_exhaustive()
    }
}
