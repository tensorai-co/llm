//! What the layers of a model consist of.

use nn::{DType, LayerNorm, Linear, Pages, RmsNorm, Tensor, affine, glu, mul, rms_norm, silu};

use super::{LayerCache, Room, Step, Sum};
use crate::{
    Result,
    config::{Norm, Sizes},
    image::Patches,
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

/// One of the kinds of norms that models have
pub(crate) enum AnyNorm {
    Rms(RmsNorm),
    Layer(LayerNorm),
    Groups(GroupNorm),
    Gated(Box<GatedNorm>),
    /// None at all
    Nothing,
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
        let y = rms_norm(&parts, None, self.eps)?.reshape(shape)?;
        mul(&y.cast(DType::F32)?, &self.weight)?.cast(x.dtype())
    }
}

impl AnyNorm {
    pub fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        match self {
            Self::Rms(norm) => norm.forward(x),
            Self::Layer(norm) => norm.forward(x),
            Self::Groups(norm) => norm.forward(x),
            Self::Gated(norm) => norm.forward(x),
            Self::Nothing => Ok(x.clone()),
        }
    }

    /// See [`Sum::normalized`].
    pub fn sum(&self, x: Sum) -> nn::Result<(Tensor, Tensor)> {
        match self {
            Self::Rms(norm) => x.normalized(norm),
            Self::Layer(_) | Self::Groups(_) | Self::Gated(_) | Self::Nothing => {
                let x = x.tensor()?;
                let y = self.forward(&x)?;
                Ok((x, y))
            }
        }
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
    /// `x` is what the first layer gets. For parts of pictures, the token is 0, unless it
    /// [`sees_pictures`](Self::sees_pictures).
    fn forward(&self, tokens: &Tensor, x: &Tensor) -> nn::Result<Tensor>;

    /// Whether it gets the tokens that stand for pictures, too
    fn sees_pictures(&self) -> bool {
        false
    }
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

/// Most models multiply with 1, which needs no work.
pub(crate) fn times(x: Tensor, factor: f32) -> nn::Result<Tensor> {
    if factor == 1.0 {
        return Ok(x);
    }
    affine(&x, factor, 0.0)
}
