//! Nemotron Labs Dory 2 from NVIDIA. Its layers in the middle run several times, and know each
//! time how far they are.

mod config;
mod product;

use nn::{DType, Linear, RmsNorm, Tensor, add, affine, mul, sigmoid, silu, softplus, sub};

use self::{
    config::{Config, Kind},
    product::Product,
};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, AttentionConfig, Between, Plain},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "dory2",
    compared: &[
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/9707c00c3ead134b9aa301a8ee568b03607e25a3",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

enum Part {
    Product(Box<Product>),
    Attention(Box<Attention>),
    FeedForward(Box<Plain>),
}

/// What changes each time that a layer runs
struct Changes {
    norm: RmsNorm,
    /// Added after the norm
    shift: Tensor,
    /// For the values between the two small layers
    between: Tensor,
    /// For the result
    gate: Tensor,
}

/// A layer with only one part
struct One {
    part: Part,
    /// If the layer runs only once, and does not know it
    norm: Option<RmsNorm>,
    /// Two small layers in front of it, for the others
    small: Option<[Linear; 2]>,
}

/// What happens before and after the layers in the middle
struct Seam {
    /// For what goes in, except for the first time
    start: Option<(RmsNorm, Tensor, Tensor)>,
    /// How much of the result counts, after the first numbers of `Dory`
    rate: Tensor,
}

/// The whole model
struct Dory {
    layers: Vec<One>,
    parts: [usize; 3],
    /// For each time that the layers in the middle run, and then for those after them
    changes: Vec<Vec<Changes>>,
    seams: Vec<Seam>,
    /// Says for each token how much of the result counts
    rates: Linear,
}

/// Makes the numbers for one time from `place`.
struct Numbers<'a> {
    weights: &'a Weights<'a>,
    place: Tensor,
}

impl Numbers<'_> {
    /// Adds `start` to each of them.
    fn get(&self, name: &str, size: usize, start: f32) -> Result<Tensor> {
        let from = self.place.shape()[1];
        let weight = format!("{name}.weight");
        let weight = self.weights.tensor_as(&weight, &[size, from], DType::F32)?;
        let bias = format!("{name}.bias");
        let bias = self.weights.tensor_as(&bias, &[size], DType::F32)?;
        let y = Linear::new(weight, Some(bias)).forward(&self.place)?;
        Ok(affine(&y.reshape([size])?, 1.0, start)?)
    }

    /// The same in the type of the model
    fn rounded(&self, name: &str, size: usize, start: f32) -> Result<Tensor> {
        Ok(self.get(name, size, start)?.cast(self.weights.dtype())?)
    }
}

/// Says how far the model is, and how often its middle runs. Both are up to 1.
fn numbers<'a>(
    weights: &'a Weights<'a>,
    size: usize,
    done: f32,
    budget: f32,
) -> Result<Numbers<'a>> {
    let half = size / 2;
    let speed = |i: usize| 100.0 * (-(100.0_f32).ln() * i as f32 / half as f32).exp();
    let waves = [done, budget].into_iter().flat_map(|value| {
        let turns = (0..half).map(move |i| value * speed(i));
        turns.clone().map(f32::cos).chain(turns.map(f32::sin))
    });
    let waves: Vec<_> = waves.collect();
    let waves = Tensor::from_slice(&waves, [1, waves.len()], weights.device())?;
    let layer = |number: usize, place| {
        let of_place = Numbers { weights, place };
        let y = of_place.get(&format!("model.loop_conditioner.mlp.{number}"), size, 0.0)?;
        Ok::<_, crate::Error>(y.reshape([1, size])?)
    };
    let place = layer(2, silu(&layer(0, waves)?)?)?;
    Ok(Numbers { weights, place })
}

impl One {
    fn open(weights: &Weights, index: usize, config: &Config) -> Result<Self> {
        let (sizes, hidden) = (&config.sizes, config.sizes.hidden);
        let name = |part: &str| format!("model.layers.{index}.{part}");
        let mixer = name("mixer");
        let part = match config.kinds[index] {
            Kind::Product => {
                Part::Product(Product::open(weights, &mixer, config.product, sizes.norm)?.into())
            }
            Kind::Attention => {
                let settings = AttentionConfig::new(sizes, None);
                Part::Attention(Attention::open(weights, &mixer, settings)?.into())
            }
            Kind::FeedForward => {
                let shape = [hidden, config.inner];
                Part::FeedForward(Plain::open(weights, &mixer, shape, Between::Squares)?.into())
            }
        };
        let knows = index >= config.parts[0];
        let small = |part: &str, [out, r#in]: [usize; 2]| {
            let name = name(&format!("loop_conditioning.{part}"));
            weights.linear(&name, out, r#in, false)
        };
        let (rank, norm) = (config.rank, name("norm"));
        let norm = || weights.rms_norm(&norm, hidden, sizes.norm);
        let both = || -> Result<_> {
            Ok([
                small("down_proj", [rank, hidden])?,
                small("up_proj", [hidden, rank])?,
            ])
        };
        Ok(Self {
            part,
            norm: (!knows).then(norm).transpose()?,
            small: knows.then(both).transpose()?,
        })
    }

    fn forward(
        &self,
        x: Sum,
        changes: Option<&Changes>,
        step: &Step,
        cache: Option<&LayerCache>,
    ) -> nn::Result<Sum> {
        let norm = changes.map(|changes| &changes.norm).or(self.norm.as_ref());
        let (x, mut y) = x.normalized(norm.expect("there is always one of them"))?;
        if let (Some(changes), Some([down, up])) = (changes, &self.small) {
            y = add(&y, &changes.shift)?;
            let between = mul(&down.forward(&y)?, &changes.between)?;
            y = add(&y, &up.forward(&between)?)?;
        }
        let cache = || cache.expect("this part has a cache");
        let y = match &self.part {
            Part::Product(product) => product.forward(&y, step, cache())?,
            Part::Attention(attention) => attention.forward(&y, step.pages, cache())?,
            Part::FeedForward(feed_forward) => feed_forward.forward(&y)?,
        };
        let y = match changes {
            Some(changes) => mul(&y, &changes.gate)?,
            None => y,
        };
        Ok(Sum::new(x, y))
    }

    fn cache(&self, room: Room) -> nn::Result<Option<LayerCache>> {
        match &self.part {
            Part::Product(product) => product.cache(room).map(Some),
            Part::Attention(attention) => attention.cache(room).map(Some),
            Part::FeedForward(_) => Ok(None),
        }
    }
}

impl Changes {
    fn open(numbers: &Numbers, index: usize, config: &Config) -> Result<Self> {
        let (weights, hidden) = (numbers.weights, config.sizes.hidden);
        let name = |part: &str| format!("model.layers.{index}.loop_conditioning.{part}");
        let norm = format!("model.layers.{index}.norm.weight");
        let norm = weights.tensor_as(&norm, &[hidden], DType::F32)?;
        let norm = mul(&norm, &numbers.get(&name("gamma_head"), hidden, 1.0)?)?;
        Ok(Self {
            norm: RmsNorm::new(norm, config.sizes.norm.eps),
            shift: numbers.rounded(&name("beta_head"), hidden, 0.0)?,
            between: numbers.rounded(&name("adapter_gate"), config.rank, 0.0)?,
            gate: numbers.rounded(&name("gate_head"), hidden, 1.0)?,
        })
    }
}

impl Seam {
    fn open(numbers: &Numbers, is_first: bool, config: &Config) -> Result<Self> {
        let (weights, hidden) = (numbers.weights, config.sizes.hidden);
        let name = |part: &str| format!("model.loop_seam.{part}");
        let start = || -> Result<_> {
            let norm = weights.tensor_as(&name("entry_norm.weight"), &[hidden], DType::F32)?;
            let norm = mul(&norm, &numbers.get(&name("entry_gamma"), hidden, 1.0)?)?;
            Ok((
                RmsNorm::new(norm, config.sizes.norm.eps),
                numbers.rounded(&name("entry_beta"), hidden, 0.0)?,
                numbers.rounded(&name("input_mix"), hidden, 0.0)?,
            ))
        };
        let gate = numbers.get(&name("exit_gate"), hidden, f32::from(u8::from(is_first)))?;
        let rate = weights.tensor_as("model.state_update.base_alpha_raw", &[hidden], DType::F32)?;
        let rate = mul(&softplus(&rate)?, &gate)?;
        Ok(Self {
            start: (!is_first).then(start).transpose()?,
            rate: rate.cast(weights.dtype())?,
        })
    }
}

impl Dory {
    fn open(weights: &Weights, config: &Config) -> Result<Self> {
        let (hidden, times) = (config.sizes.hidden, config.times);
        let [first, repeated, _] = config.parts;
        let most = config.most_times;
        let budget = times.min(most) as f32 / most as f32;
        let (mut changes, mut seams) = (Vec::new(), Vec::new());
        for time in 0..=times {
            let done = (time + 1).min(times) as f32 / times as f32;
            let numbers = numbers(weights, config.place, done, budget)?;
            let layers = if time < times {
                seams.push(Seam::open(&numbers, time == 0, config)?);
                first..first + repeated
            } else {
                first + repeated..config.sizes.layers
            };
            let open = |index| Changes::open(&numbers, index, config);
            changes.push(layers.map(open).collect::<Result<_>>()?);
        }
        if times == 1 {
            // For later times, which do not come
            weights.ignore_parts(&["model.loop_seam."]);
        }
        let open = |index| One::open(weights, index, config);
        Ok(Self {
            layers: (0..config.sizes.layers).map(open).collect::<Result<_>>()?,
            parts: config.parts,
            changes,
            seams,
            rates: weights.linear("model.state_update.proj", hidden, hidden, true)?,
        })
    }

    /// All layers in the order in which they run, each as often as it does
    fn in_order(&self) -> impl Iterator<Item = &One> {
        let [first, repeated, _] = self.parts;
        let middle = &self.layers[first..first + repeated];
        let middle = self.seams.iter().flat_map(move |_| middle);
        let (before, after) = (&self.layers[..first], &self.layers[first + repeated..]);
        before.iter().chain(middle).chain(after)
    }
}

impl Layer for Dory {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let [first, repeated, _] = self.parts;
        let mut caches = step.caches[index].iter();
        let mut run = |x: Sum, layer: &One, changes: Option<&Changes>| {
            let has_cache = !matches!(layer.part, Part::FeedForward(_));
            let cache = has_cache.then(|| caches.next()).flatten();
            layer.forward(x, changes, step, cache)
        };
        let (before, others) = self.layers.split_at(first);
        let (middle, after) = others.split_at(repeated);
        let x = before.iter().try_fold(x, |x, layer| run(x, layer, None))?;

        let start = x.tensor()?;
        let mut state = start.clone();
        for (seam, changes) in self.seams.iter().zip(&self.changes) {
            let both = add(&state, &start)?;
            let x = match &seam.start {
                None => both.clone(),
                Some((norm, shift, share)) => {
                    let x = add(&norm.forward(&both)?, shift)?;
                    add(&x, &mul(&start, share)?)?
                }
            };
            let mut layers = middle.iter().zip(changes);
            let x = layers.try_fold(x.into(), |x, (layer, one)| run(x, layer, Some(one)))?;
            let rate = mul(&sigmoid(&self.rates.forward(&both)?)?, &seam.rate)?;
            state = add(&state, &mul(&sub(&x.tensor()?, &state)?, &rate)?)?;
        }
        let changes = self.changes.last().into_iter().flatten();
        let mut layers = after.iter().zip(changes);
        layers.try_fold(state.into(), |x, (layer, one)| run(x, layer, Some(one)))
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        let caches = self.in_order().map(|layer| layer.cache(room));
        caches.filter_map(Result::transpose).collect()
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let mut config = Config::read(settings)?;
    weights.rename(&[("model.norm.", "model.norm_f.")]);
    let whole = Dory::open(weights, &config)?;
    let whole = std::cell::Cell::new(Some(whole));
    config.sizes.layers = 1; // with everything
    Decoder::build_layers(&config.sizes, weights, |_, _| {
        Ok(Box::new(whole.take().expect("there is only one layer")))
    })
}
