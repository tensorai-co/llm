use std::{
    cell::{OnceCell, RefCell},
    path::Path,
};

use nn::{
    DType, Device, Embedding, LayerNorm, Linear, Pages, RmsNorm, Sequence, Tensor, add,
    add_rms_norm, affine, glu, mul, rms_norm, silu, tanh,
};

use crate::{
    Error, Result, catalog,
    config::{Factors, Norm, Sizes},
    image::{Cut, Patches},
    models,
    weights::Weights,
};

/// How a layer looks at other positions.
pub(crate) trait Mixer: Send + Sync {
    /// Reads and extends `cache`.
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor>;

    /// An empty cache.
    fn cache(&self, room: Room) -> nn::Result<LayerCache>;
}

/// What a layer does with each position on its own.
pub(crate) trait FeedForward: Send + Sync {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor>;
}

/// The two parts of a layer that differ between models.
pub(crate) type Parts = (Box<dyn Mixer>, Box<dyn FeedForward>);

/// What all layers get in one step.
pub(crate) struct Step<'a> {
    pub pages: &'a Pages,
    /// Of all layers, because some read what another one has written
    pub caches: &'a [Vec<LayerCache>],
    /// See [`Extra`]
    pub extra: Option<&'a Tensor>,
    /// What a layer leaves for later ones, in models where they need it
    pub left: RefCell<Option<Tensor>>,
    /// See [`Decoder::forward_ahead`]
    pub ahead: bool,
    /// The same step for layers that do several things for each token, one after the other.
    /// See [`Step::several`]
    pub several: OnceCell<Pages>,
}

impl Step<'_> {
    /// Describes this step as if each token was `count` of them. All layers have to use the
    /// same number.
    pub fn several(&self, count: usize) -> nn::Result<&Pages> {
        if let Some(pages) = self.several.get() {
            return Ok(pages);
        }
        let longer = |sequence: &Sequence| Sequence {
            pages: sequence.pages.clone(),
            cached: sequence.cached * count,
            new: sequence.new * count,
            state: sequence.state,
            sees_ahead: sequence.sees_ahead,
        };
        let sequences: Vec<_> = self.pages.sequences().iter().map(longer).collect();
        let device = self.pages.slots().device();
        let pages = Pages::new(self.pages.page_length() * count, &sequences, device)?;
        Ok(self.several.get_or_init(|| pages))
    }
}

/// What goes from one part of a model to the next: a tensor, and what the last part adds to
/// it. Most parts begin with a norm, and adding both at the same time is faster.
pub(crate) struct Sum {
    x: Tensor,
    added: Option<Tensor>,
}

impl Sum {
    pub fn new(x: Tensor, added: Tensor) -> Self {
        let added = Some(added);
        Self { x, added }
    }

    pub fn tensor(self) -> nn::Result<Tensor> {
        match &self.added {
            Some(added) => add(&self.x, added),
            None => Ok(self.x),
        }
    }

    /// The tensor, and the same after `norm`.
    pub fn normalized(self, norm: &RmsNorm) -> nn::Result<(Tensor, Tensor)> {
        if let Some(added) = &self.added {
            return add_rms_norm(&self.x, added, norm);
        }
        let y = norm.forward(&self.x)?;
        Ok((self.x, y))
    }
}

/// One of the kinds of norms that models have
pub(crate) enum AnyNorm {
    Rms(RmsNorm),
    Layer(LayerNorm),
    Groups(GroupNorm),
    Gated(Box<GatedNorm>),
}

/// Its own result decides how much of each value to keep.
pub(crate) struct GatedNorm {
    pub norm: RmsNorm,
    /// The small layers for that
    pub gates: [Linear; 2],
    /// For the result
    pub factor: f32,
}

impl GatedNorm {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let x = self.norm.forward(x)?;
        let [first, second] = &self.gates;
        let gates = second.forward(&silu(&first.forward(&x)?)?)?;
        times(glu(&x, &gates)?, self.factor)
    }
}

/// The same as [`RmsNorm`] for each of several parts of a row
pub(crate) struct GroupNorm {
    pub weight: Tensor,
    pub groups: usize,
    pub eps: f32,
}

impl GroupNorm {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let shape = x.shape().to_vec();
        let size = self.weight.len() / self.groups;
        let parts = x.reshape([x.len() / size, size])?;
        mul(
            &rms_norm(&parts, None, self.eps)?.reshape(shape)?,
            &self.weight,
        )
    }
}

impl AnyNorm {
    pub fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        match self {
            Self::Rms(norm) => norm.forward(x),
            Self::Layer(norm) => norm.forward(x),
            Self::Groups(norm) => norm.forward(x),
            Self::Gated(norm) => norm.forward(x),
        }
    }

    /// See [`Sum::normalized`].
    pub fn sum(&self, x: Sum) -> nn::Result<(Tensor, Tensor)> {
        match self {
            Self::Rms(norm) => x.normalized(norm),
            Self::Layer(_) | Self::Groups(_) | Self::Gated(_) => {
                let x = x.tensor()?;
                let y = self.forward(&x)?;
                Ok((x, y))
            }
        }
    }
}

impl From<Tensor> for Sum {
    fn from(x: Tensor) -> Self {
        Self { x, added: None }
    }
}

/// One layer of a model.
pub(crate) trait Layer: Send + Sync {
    /// `index` is the number of this layer.
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum>;

    /// An empty cache for each part that needs one.
    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>>;
}

/// Something that is made from the tokens once, for all layers.
pub(crate) trait Extra: Send + Sync {
    /// `x` is what the first layer gets. For parts of pictures, the token is 0.
    fn forward(&self, tokens: &Tensor, x: &Tensor) -> nn::Result<Tensor>;
}

/// The part of a model that looks at pictures.
pub(crate) trait Vision: Send + Sync {
    /// One vector for each group of patches, as the first layer of the decoder gets them.
    fn forward(&self, patches: &Patches) -> nn::Result<Tensor>;
}

/// Vectors of pictures, and the rows of the step that get them instead of their tokens
pub(crate) struct Seen {
    pub rows: Tensor,
    pub vectors: Tensor,
}

/// Which weights normalize what a part of a layer gets, and what it gives
#[derive(Debug, Clone, Copy)]
pub(crate) struct NormNames {
    pub before: Option<&'static str>,
    pub after: Option<&'static str>,
}

/// The names of most models, which normalize what each part gets
pub(crate) const BEFORE: [NormNames; 2] = [
    NormNames {
        before: Some("input_layernorm"),
        after: None,
    },
    NormNames {
        before: Some("post_attention_layernorm"),
        after: None,
    },
];

/// The names of models that normalize what each part gives
pub(crate) const AFTER: [NormNames; 2] = [
    NormNames {
        before: None,
        after: Some("post_attention_layernorm"),
    },
    NormNames {
        before: None,
        after: Some("post_feedforward_layernorm"),
    },
];

/// The two norms of [`NormNames`]
struct Norms {
    before: Option<AnyNorm>,
    after: Option<AnyNorm>,
}

/// The layer of most models. The result of each part is added.
pub(crate) struct Common {
    mixer: Box<dyn Mixer>,
    mixer_norms: Norms,
    feed_forward: Box<dyn FeedForward>,
    feed_forward_norms: Norms,
    /// For what each part adds
    factor: f32,
}

impl Common {
    /// The weights of the layer start with `name`. `norms` are for the first and for the
    /// second part.
    pub fn open(
        weights: &Weights,
        name: &str,
        sizes: &Sizes,
        norms: &[NormNames; 2],
        (mixer, feed_forward): Parts,
    ) -> Result<Self> {
        Self::open_with(
            weights,
            name,
            sizes,
            norms,
            [sizes.norm; 3],
            (mixer, feed_forward),
        )
    }

    /// The same for models where not all norms work in the same way. The settings are for
    /// those before the two parts, after the first one, and after the second one.
    pub fn open_with(
        weights: &Weights,
        name: &str,
        sizes: &Sizes,
        norms: &[NormNames; 2],
        [before, after @ ..]: [Norm; 3],
        (mixer, feed_forward): Parts,
    ) -> Result<Self> {
        let open = |part: usize| -> Result<_> {
            let one = |name_of: Option<&str>, norm| {
                let norm = |part| weights.norm(&format!("{name}.{part}"), sizes.hidden, norm);
                name_of.map(norm).transpose()
            };
            Ok(Norms {
                before: one(norms[part].before, before)?,
                after: one(norms[part].after, after[part])?,
            })
        };
        Ok(Self {
            mixer,
            mixer_norms: open(0)?,
            feed_forward,
            feed_forward_norms: open(1)?,
            factor: sizes.factors.residual,
        })
    }

    /// Runs one part, and adds what it gives.
    fn add(
        &self,
        x: Sum,
        norms: &Norms,
        part: impl Fn(&Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Sum> {
        let (x, mut y) = match &norms.before {
            Some(norm) => norm.sum(x)?,
            None => {
                let x = x.tensor()?;
                (x.clone(), x)
            }
        };
        y = part(&y)?;
        if let Some(norm) = &norms.after {
            y = norm.forward(&y)?;
        }
        Ok(Sum::new(x, times(y, self.factor)?))
    }
}

impl Layer for Common {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let cache = &step.caches[index][0];
        let x = self.add(x, &self.mixer_norms, |x| {
            self.mixer.forward(x, step.pages, cache)
        })?;
        self.add(x, &self.feed_forward_norms, |x| {
            self.feed_forward.forward(x)
        })
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        Ok(vec![self.mixer.cache(room)?])
    }
}

/// All numbers below this
fn all(count: usize) -> Vec<i32> {
    (0..count as i32).collect()
}

/// Most models multiply with 1, which needs no work.
pub(crate) fn times(x: Tensor, factor: f32) -> nn::Result<Tensor> {
    if factor == 1.0 {
        return Ok(x);
    }
    affine(&x, factor, 0.0)
}

/// What fits into a cache, for all sequences together.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Room {
    pub positions: usize,
    pub sequences: usize,
}

/// What a layer needs more memory for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Per {
    /// For each position, as in attention
    Position,
    /// For each sequence, however long it is
    Sequence,
}

/// What one part of a layer remembers about earlier positions.
#[derive(Debug)]
pub(crate) struct LayerCache {
    pub per: Per,
    /// Keys and values, or whatever the layer needs
    pub parts: [Tensor; 2],
}

/// What a [`Decoder`] remembers about the tokens it has seen.
///
/// Several sequences can share one cache. [`nn::Pages`] says which part belongs
/// to which sequence.
#[derive(Debug)]
pub struct Cache {
    layers: Vec<Vec<LayerCache>>,
    room: Room,
}

impl Cache {
    /// How many positions fit, for all sequences together.
    pub fn positions(&self) -> usize {
        self.room.positions
    }

    /// How many sequences fit, if some layers keep a state for each of them.
    /// Otherwise there is no limit.
    pub fn sequences(&self) -> Option<usize> {
        let mut layers = self.layers.iter().flatten();
        let has_states = layers.any(|layer| layer.per == Per::Sequence);
        has_states.then_some(self.room.sequences)
    }

    /// The bytes that each part needs for one position or one sequence.
    fn sizes(&self, per: Per) -> impl Iterator<Item = usize> + Clone {
        let count = match per {
            Per::Position => self.room.positions,
            Per::Sequence => self.room.sequences,
        };
        let layers = self
            .layers
            .iter()
            .flatten()
            .filter(move |layer| layer.per == per);
        let parts = layers.flat_map(|layer| &layer.parts);
        parts.map(move |x| x.len() * x.dtype().size() / count.max(1))
    }

    /// How many positions or sequences a cache of this kind can have in this many
    /// bytes.
    pub(crate) fn fits(&self, per: Per, bytes: usize) -> usize {
        let sizes = self.sizes(per).filter(|&size| size > 0);
        let all: usize = sizes.clone().sum();
        // This finds the largest cache that wastes nothing.
        let round = |bytes: usize| bytes - bytes % block(bytes);
        let fits = |size: usize| round((bytes as f64 / all as f64 * size as f64) as usize) / size;
        sizes.map(fits).min().unwrap_or(0)
    }

    /// The bytes that a cache of this kind needs for this many.
    pub(crate) fn needs(&self, per: Per, count: usize) -> usize {
        let needs = |size: usize| (size * count).next_multiple_of(block(size * count));
        self.sizes(per).map(needs).sum()
    }
}

/// `nn` keeps large blocks in sizes that are 16 to a power of two. This is the step
/// between them.
fn block(bytes: usize) -> usize {
    (bytes.next_power_of_two() / 16).max(512)
}

/// How to open a model. Start with [`Decoder::options`].
#[derive(Debug, Clone)]
pub struct Options {
    device: Device,
    dtype: DType,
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
        models::open(folder.as_ref(), weights, self.dtype, &self.device)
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
    /// For a norm without weights that each row of the embedding goes through
    row_norm: Option<f32>,
    extra: Option<Box<dyn Extra>>,
    layers: Vec<Box<dyn Layer>>,
    norm: AnyNorm,
    head: Linear,
    factors: Factors,
    /// One more factor for the score of each token
    score_factors: Option<Tensor>,
    device: Device,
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
            device: Device::best(),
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
        let layer = |index| layer(index, &format!("model.layers.{index}"));
        Ok(Self {
            embedding,
            row_norm: sizes.even_rows.then_some(sizes.norm.eps),
            extra: None,
            layers: (0..sizes.layers).map(layer).collect::<Result<_>>()?,
            norm: weights.norm("model.norm", sizes.hidden, sizes.norm)?,
            head,
            factors: sizes.factors,
            score_factors: None,
            device: weights.device().clone(),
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
        let factors = Tensor::from_slice(factors, [factors.len()], &self.device)?;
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
        let old = Tensor::from_slice(&all(self.vocabulary), [self.vocabulary], &self.device)?;
        let old = self.embedding.forward(&old)?;
        let table = Tensor::zeros([self.vocabulary + count, hidden], old.dtype(), &self.device)?;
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

    /// Where the model runs.
    pub fn device(&self) -> &Device {
        &self.device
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
            if self.extra.is_some() {
                let empty = Tensor::zeros(tokens.shape(), tokens.dtype(), &self.device)?;
                empty.copy_from(&tokens)?;
                let zeros = Tensor::zeros(rows.shape(), tokens.dtype(), &self.device)?;
                empty.index_copy(0, rows, &zeros)?;
                tokens = empty;
            }
        }
        let extra = self.extra.as_ref();
        let extra = extra.map(|extra| extra.forward(&tokens, &x));
        let extra = extra.transpose()?;
        let step = Step {
            pages,
            caches: &cache.layers,
            extra: extra.as_ref(),
            left: RefCell::default(),
            ahead,
            several: OnceCell::new(),
        };
        let mut x = Sum::from(x);
        for (index, layer) in self.layers.iter().enumerate() {
            x = layer.forward(x, index, &step)?;
        }
        Ok(self.norm.sum(x)?.1)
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
            .field("device", &self.device)
            .field("layers", &self.layers.len())
            .field("vocabulary", &self.vocabulary)
            .field("context", &self.context)
            .finish_non_exhaustive()
    }
}
