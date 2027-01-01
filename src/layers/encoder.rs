//! Layers for the parts of a model that look at pictures. All patches of a picture see each
//! other, and there is no cache.

use std::ops::Range;

use nn::{AttentionOptions, DType, Device, Linear, Tensor, add, attention, cat, mul, rope, sub};

use crate::{
    Result,
    decoder::{AnyNorm, FeedForward},
    image::Patches,
    weights::Weights,
};

/// Pictures with more patches are worked on in [`PIECES`], where patches don't see each other.
/// The largest ones have 65,536 patches, and would need gigabytes.
const LARGE: usize = 2048;
const PIECES: usize = 8;

/// Makes some rows after the others if there are many, which needs less memory.
fn in_pieces(rows: usize, make: impl Fn(Range<usize>) -> nn::Result<Tensor>) -> nn::Result<Tensor> {
    if rows <= LARGE {
        return make(0..rows);
    }
    let size = rows.div_ceil(PIECES);
    let pieces = (0..rows).step_by(size);
    let pieces = pieces.map(|start| make(start..rows.min(start + size)));
    let pieces = pieces.collect::<nn::Result<Vec<_>>>()?;
    cat(&pieces.iter().collect::<Vec<_>>(), 0)
}

/// Where each patch is: `[2, patches]`, with the rows first
pub(crate) struct PatchPositions {
    positions: Tensor,
    /// `[2, pairs]`
    frequencies: Tensor,
}

impl PatchPositions {
    /// `speeds` says how fast each pair of values turns with the rows, and how fast others
    /// turn with the columns.
    pub fn frequencies(speeds: [Vec<f32>; 2], device: &Device) -> Result<Tensor> {
        let [rows, columns] = &speeds;
        let pairs = rows.len() + columns.len();
        let mut all = vec![0.0; 2 * pairs];
        all[..rows.len()].copy_from_slice(rows);
        all[pairs + rows.len()..].copy_from_slice(columns);
        Ok(Tensor::from_slice(&all, [2, pairs], device)?)
    }

    pub fn new(patches: &Patches, frequencies: &Tensor) -> nn::Result<Self> {
        Self::of(&patches.places().collect::<Vec<_>>(), frequencies)
    }

    /// For patches with these rows and columns
    pub fn of(places: &[[usize; 2]], frequencies: &Tensor) -> nn::Result<Self> {
        let along = |direction: usize| places.iter().map(move |place| place[direction] as i32);
        let all: Vec<_> = along(0).chain(along(1)).collect();
        Ok(Self {
            positions: Tensor::from_slice(&all, [2, places.len()], frequencies.device())?,
            frequencies: frequencies.clone(),
        })
    }
}

/// Windows of the same shape, one after the other. Patches see only those in their window.
pub(crate) struct Windows {
    pub patches: Range<usize>,
    pub count: usize,
    /// Where the patches are in their window
    pub places: PatchPositions,
}

/// Turns the pixels of each patch into one vector.
pub(crate) struct PatchInput {
    /// For each color, what it is multiplied with, and what is subtracted then
    scale: Tensor,
    shift: Tensor,
    layer: Linear,
}

impl PatchInput {
    /// `mean` and `deviation` are for colors from 0 to 1. The weight is `F32` and has a column
    /// for each value of a patch: first all red ones, then green and blue.
    pub fn new(
        [mean, deviation]: [[f32; 3]; 2],
        weight: Tensor,
        bias: Option<Tensor>,
    ) -> Result<Self> {
        let size = weight.shape()[1];
        let of_colors = |value: &dyn Fn(usize) -> f32| {
            let values: Vec<_> = (0..size).map(|at| value(at / (size / 3))).collect();
            Tensor::from_slice(&values, [1, size], weight.device())
        };
        Ok(Self {
            scale: of_colors(&|color| 1.0 / (255.0 * deviation[color]))?,
            shift: of_colors(&|color| mean[color] / deviation[color])?,
            layer: Linear::new(weight, bias),
        })
    }

    /// The result is `F32`.
    pub fn forward(&self, patches: &Patches) -> nn::Result<Tensor> {
        self.forward_with(patches, |_, x| Ok(x))
    }

    /// `finish` gets some rows of the result, and says which ones they are.
    pub fn forward_with(
        &self,
        patches: &Patches,
        finish: impl Fn(Range<usize>, Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Tensor> {
        let shape = [patches.count(), self.scale.len()];
        let x = Tensor::from_bytes(&patches.pixels, DType::U8, shape, self.scale.device())?;
        in_pieces(patches.count(), |rows| {
            let x = x.slice(0, rows.clone())?.cast(DType::F32)?;
            let x = sub(&mul(&x, &self.scale)?, &self.shift)?;
            finish(rows, self.layer.forward(&x)?)
        })
    }
}

/// Attention between all patches, and a part for each one.
pub(crate) struct EncoderLayer {
    pub heads: usize,
    /// Several heads can share their keys and values.
    pub key_heads: usize,
    /// Queries, keys and values, next to each other
    pub input: Linear,
    pub output: Linear,
    /// For what goes into attention, and into the other part
    pub norms: [AnyNorm; 2],
    pub feed_forward: Box<dyn FeedForward>,
}

impl EncoderLayer {
    /// The layer that gives queries, keys and values, from one matrix or from three
    pub fn input(weights: &Weights, names: &[String], hidden: usize, bias: bool) -> Result<Linear> {
        let each = 3 * hidden / names.len().max(1);
        let parts: Vec<_> = names.iter().map(|name| (name.clone(), each)).collect();
        weights.joined(&parts, hidden, bias)
    }

    /// Without `places`, the vectors already say where each patch is.
    pub fn forward(&self, x: &Tensor, places: Option<&PatchPositions>) -> nn::Result<Tensor> {
        let y = self.attend(&self.norms[0].forward(x)?, 1, places)?;
        self.finish(&add(x, &y)?)
    }

    pub fn forward_in(&self, x: &Tensor, windows: &[Windows]) -> nn::Result<Tensor> {
        let y = self.norms[0].forward(x)?;
        let parts = windows.iter().map(|windows| {
            let part = y.slice(0, windows.patches.clone())?;
            self.attend(&part, windows.count, Some(&windows.places))
        });
        let parts = parts.collect::<nn::Result<Vec<_>>>()?;
        self.finish(&add(x, &cat(&parts.iter().collect::<Vec<_>>(), 0)?)?)
    }

    /// The part for each patch
    fn finish(&self, x: &Tensor) -> nn::Result<Tensor> {
        let y = in_pieces(x.shape()[0], |rows| {
            let x = self.norms[1].forward(&x.slice(0, rows)?)?;
            self.feed_forward.forward(&x)
        })?;
        add(x, &y)
    }

    /// `x` has the patches of each window after those of the one before.
    fn attend(
        &self,
        x: &Tensor,
        windows: usize,
        places: Option<&PatchPositions>,
    ) -> nn::Result<Tensor> {
        let &[patches, hidden] = x.shape() else {
            return Err(nn::Error::Shape("patches are not rows".into()));
        };
        let all = self.input.forward(x)?;
        let (heads, key_heads) = (self.heads, self.key_heads);
        let count = heads + 2 * key_heads;
        let all = all.reshape([windows, patches / windows, count, hidden / heads])?;
        let part = |start, count| all.slice(2, start..start + count)?.transpose(1, 2);
        let (q, k) = (part(0, heads)?, part(heads, key_heads)?);
        let v = part(heads + key_heads, key_heads)?;
        let turn = |x: Tensor| match places {
            Some(places) => rope(&x, &places.positions, &places.frequencies),
            None => Ok(x),
        };
        let y = attention(&turn(q)?, &turn(k)?, &v, &AttentionOptions::new())?;
        self.output
            .forward(&y.transpose(1, 2)?.reshape([patches, hidden])?)
    }
}
