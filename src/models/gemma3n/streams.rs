use nn::{Linear, RmsNorm, Tensor, add, affine, cat, matmul, mean, mul, rms_norm, sub, tanh};

use crate::{Result, config::Sizes, weights::Weights};

/// Keeps the calculation away from a division by 0.
const EPS: f32 = 1e-12;

/// The root of the mean of the squares of each row
pub(super) fn length(x: &Tensor) -> nn::Result<Tensor> {
    // `rms_norm` divides by it, so this is the square of it divided by itself.
    let rows = x.shape()[0];
    mean(&mul(x, &rms_norm(x, None, EPS)?)?, 1)?.reshape([rows, 1])
}

/// The first stream of `[tokens, streams, hidden]`
pub(super) fn first(all: &Tensor) -> nn::Result<Tensor> {
    let shape = [all.shape()[0], all.shape()[2]];
    all.slice(1, 0..1)?.reshape(shape)
}

/// A layer for each stream but the first, for the start and the end of the model
pub(super) struct Turns(Vec<Linear>);

impl Turns {
    pub fn open(weights: &Weights, name: &str, streams: usize, hidden: usize) -> Result<Self> {
        let layer = |index| weights.linear(&format!("{name}.{index}"), hidden, hidden, false);
        Ok(Self((0..streams - 1).map(layer).collect::<Result<_>>()?))
    }

    /// All streams of `x`. Each row of the others gets the length that it has in the first.
    fn turn(&self, x: impl Fn(usize) -> nn::Result<Tensor>) -> nn::Result<Vec<Tensor>> {
        let start = x(0)?;
        let wanted = length(&start)?;
        let mut all = vec![start];
        for (index, layer) in self.0.iter().enumerate() {
            let y = rms_norm(&layer.forward(&x(index + 1)?)?, None, EPS)?;
            all.push(mul(&y, &wanted)?);
        }
        Ok(all)
    }

    /// From `[tokens, hidden]` to `[tokens, streams, hidden]`
    pub fn split(&self, x: &Tensor) -> nn::Result<Tensor> {
        let shape = [x.shape()[0], 1, x.shape()[1]];
        let all = self.turn(|_| Ok(x.clone()))?;
        let all = all.iter().map(|x| x.reshape(shape));
        let all = all.collect::<nn::Result<Vec<_>>>()?;
        cat(&all.iter().collect::<Vec<_>>(), 1)
    }

    /// The other way around
    pub fn join(&self, all: &Tensor) -> nn::Result<Tensor> {
        let shape = [all.shape()[0], all.shape()[2]];
        let all = self.turn(|index| all.slice(1, index..index + 1)?.reshape(shape))?;
        let mut sum = all[0].clone();
        for x in &all[1..] {
            sum = add(&sum, x)?;
        }
        affine(&sum, 1.0 / all.len() as f32, 0.0)
    }
}

/// What a layer does with all streams, before and after its other parts
pub(super) struct Streams {
    norm: RmsNorm,
    router: Linear,
    mix: Linear,
    correct: Linear,
    /// For the first stream, before the part for each layer
    scale: Tensor,
    count: usize,
}

impl Streams {
    pub fn open(weights: &Weights, name: &str, count: usize, sizes: &Sizes) -> Result<Self> {
        let (name, hidden) = (|part: &str| format!("{name}.{part}"), sizes.hidden);
        let layer = |part, out, r#in| weights.linear(&name(part), out, r#in, false);
        Ok(Self {
            norm: weights.rms_norm(&name("router_norm"), hidden, sizes.norm)?,
            router: layer("modality_router", count, hidden)?,
            mix: layer("prediction_coefs", count * count, count)?,
            correct: layer("correction_coefs", count, count)?,
            scale: weights.tensor(&name("correct_output_scale"), &[hidden])?,
            count,
        })
    }

    /// A few numbers for each token, which decide the rest
    fn route(&self, x: &Tensor) -> nn::Result<Tensor> {
        let x = affine(&self.norm.forward(x)?, 1.0 / x.shape()[1] as f32, 0.0)?;
        tanh(&self.router.forward(&x)?)
    }

    /// Adds a mix of all streams to each one.
    pub fn mix(&self, all: &Tensor) -> nn::Result<Tensor> {
        let mix = self.mix.forward(&self.route(&first(all)?)?)?;
        let mix = mix.reshape([mix.shape()[0], self.count, self.count])?;
        add(&matmul(&mix, all)?, all)
    }

    /// Adds what the layer has changed to all streams. `extra` gets the first one of the
    /// result, and gives something for the others.
    pub fn correct(
        &self,
        all: &Tensor,
        x: &Tensor,
        extra: impl Fn(&Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Tensor> {
        let (rows, hidden) = (x.shape()[0], x.shape()[1]);
        let change = sub(x, &first(all)?)?.reshape([rows, 1, hidden])?;
        let parts = affine(&self.correct.forward(&self.route(x)?)?, 1.0, 1.0)?;
        let parts = parts.reshape([rows, self.count, 1])?;
        let all = add(all, &mul(&change, &parts)?)?;

        let extra = extra(&mul(&first(&all)?, &self.scale)?)?;
        let others = all.slice(1, 1..self.count)?;
        let others = add(&others, &extra.reshape([rows, 1, hidden])?)?;
        cat(&[&all.slice(1, 0..1)?, &others], 1)
    }
}
