use std::f64::consts::PI;

use nn::{Device, Tensor, affine, embedding, mul, rope, rope_interleaved};
use serde_json::{Map, Value};

use crate::{
    Error, Result,
    config::{Settings, Sizes},
};

/// Rotary position embeddings: queries and keys are turned by an angle that
/// grows with their position.
#[derive(Clone)]
pub(crate) struct Rope {
    base: f64,
    frequencies: Tensor,
    /// `[3, pairs]`, for models that count time, rows and columns of pictures on their own
    spatial: Option<Tensor>,
    /// Multiplies the result
    scale: f32,
    /// See [`score_scale`](Self::score_scale)
    score_scale: f32,
    /// Whether each value turns together with the one next to it, and not with the one
    /// half of the size further
    neighbors: bool,
    /// Factors for each value of the queries, if only some of them turn. They keep
    /// `scale` away from the others.
    rest: Option<Tensor>,
    /// One more factor for the queries at each position
    sharpness: Option<Tensor>,
}

impl Rope {
    /// From the old or the new form of these settings.
    pub fn read(settings: &mut Settings, sizes: &Sizes, device: &Device) -> Result<Self> {
        let mut base: Option<f64> = settings.optional("rope_theta")?;
        // Some models turn only the first part of each query and key.
        let mut part: Option<f64> = settings.optional(PART)?;
        let neighbors = settings.optional(NEIGHBORS)?.unwrap_or(false);
        let (mut scaling, mut sections) = (None, None);
        for name in ["rope_scaling", "rope_parameters"] {
            if let Some(mut group) = settings.group(name)? {
                base = group.optional("rope_theta")?.or(base);
                part = group.optional(PART)?.or(part);
                // Pictures have a position in each of three directions. For text, all three
                // are the same.
                sections = group.optional::<[usize; 3]>("mrope_section")?.or(sections);
                if !group.optional("mrope_interleaved")?.unwrap_or(false) {
                    sections = None; // An older way to mix them, which no model here has
                }
                // Microsoft has this outside of the group.
                const ORIGINAL: &str = "original_max_position_embeddings";
                let is_long = |name| group.is(name, "longrope");
                if (is_long("rope_type") || is_long("type"))
                    && let Some(original) = settings.optional::<usize>(ORIGINAL)?
                {
                    group.default(ORIGINAL, original);
                }
                scaling = Some(group);
            }
        }
        let base = base.ok_or_else(|| Error::Config("`rope_theta` is missing".into()))?;
        let dim = turned(sizes.head_dim, part)?;
        let sharpness = scaling
            .as_mut()
            .map(|group| sharpness(group, sizes, device));
        let sharpness = sharpness.transpose()?.flatten();
        let (frequencies, scale, score_scale) = match scaling {
            Some(scaling) => scaled(scaling, dim, base, sizes.context)?,
            None => (plain(dim, base), 1.0, 1.0),
        };
        let frequencies: Vec<_> = frequencies.into_iter().map(|value| value as f32).collect();
        let rest = if scale != 1.0 && dim < sizes.head_dim {
            let factor = |value| {
                if value < dim {
                    1.0
                } else {
                    (scale * scale).recip() as f32
                }
            };
            let factors: Vec<_> = (0..sizes.head_dim).map(factor).collect();
            Some(Tensor::from_slice(&factors, [factors.len()], device)?)
        } else {
            None
        };
        let spatial = sections.map(|sections| {
            let values = spatial(&frequencies, sections);
            Tensor::from_slice(&values, [3, frequencies.len()], device)
        });
        Ok(Self {
            base,
            frequencies: Tensor::from_slice(&frequencies, [frequencies.len()], device)?,
            spatial: spatial.transpose()?,
            scale: scale as f32,
            score_scale: score_scale as f32,
            neighbors,
            rest,
            sharpness,
        })
    }

    /// For layers that see all positions, and for those with a window. Only the first ones
    /// turn slower for long texts.
    pub fn read_both(settings: &mut Settings, sizes: &Sizes, device: &Device) -> Result<[Self; 2]> {
        const NAME: &str = "rope_parameters";
        let mut groups = match settings.optional::<Map<String, Value>>(NAME)? {
            // One group for all layers. Some files have both forms, and then the groups for each
            // kind of layer count.
            Some(group) if !group.contains_key("full_attention") => {
                let names = ["full_attention", "sliding_attention"];
                let groups = names.map(|name| (name.to_owned(), group.clone().into()));
                groups.into_iter().collect()
            }
            Some(groups) => groups,
            None => {
                // The older form has one group, and often the same base for all layers.
                let base: Value = settings.required("rope_theta")?;
                let near: Option<Value> = settings.optional("rope_local_base_freq")?;
                let scaling: Option<Map<String, Value>> = settings.optional("rope_scaling")?;
                let mut full = scaling.unwrap_or_default();
                full.insert("rope_theta".into(), base.clone());
                let near = serde_json::json!({ "rope_theta": near.unwrap_or(base) });
                let groups = [("full_attention", full.into()), ("sliding_attention", near)];
                let groups = groups.map(|(name, group): (&str, Value)| (name.to_owned(), group));
                groups.into_iter().collect()
            }
        };
        let neighbors: bool = settings.optional(NEIGHBORS)?.unwrap_or(false);
        let mut rope = |kind| {
            settings.default(NEIGHBORS, neighbors);
            settings.default(NAME, groups.remove(kind).unwrap_or_default());
            Self::read(settings, sizes, device)
        };
        Ok([rope("full_attention")?, rope("sliding_attention")?])
    }

    /// For models with different settings for some of the layers.
    pub fn of_layers(mut settings: Settings, head_dim: usize, device: &Device) -> Result<Self> {
        let base: f64 = settings.required("rope_theta")?;
        let kind: Option<String> = settings.optional("rope_type")?;
        let part = settings.optional(PART)?;
        settings.finish()?;
        let mut frequencies = plain(head_dim, base);
        match kind.as_deref() {
            None | Some("default") if part.is_none() => {}
            // The other pairs stay as they are.
            Some("proportional") => frequencies[turned(head_dim, part)? / 2..].fill(0.0),
            _ => {
                let kind = kind.unwrap_or_else(|| "default".into());
                let message = format!("`rope_type` is \"{kind}\", which is not supported here");
                return Err(Error::Config(message));
            }
        }
        Ok(Self::simple(&frequencies, base, device)?)
    }

    /// For models where the first `dim` values of each query and key turn, each one together
    /// with the one next to it.
    pub fn of_neighbors(dim: usize, base: f64, device: &Device) -> Result<Self> {
        Ok(Self {
            neighbors: true,
            ..Self::simple(&plain(dim, base), base, device)?
        })
    }

    /// For layers that do not know where each position is, but look at the others more sharply
    /// from there: queries are multiplied with `factor`, and nothing turns.
    pub fn only_sharper(
        positions: usize,
        factor: impl Fn(usize) -> f32,
        device: &Device,
    ) -> Result<Self> {
        let factors: Vec<_> = (0..positions).map(factor).collect();
        Ok(Self {
            sharpness: Some(Tensor::from_slice(&factors, [positions, 1], device)?),
            ..Self::simple(&[0.0], 1.0, device)?
        })
    }

    fn simple(frequencies: &[f64], base: f64, device: &Device) -> nn::Result<Self> {
        let frequencies: Vec<_> = frequencies.iter().map(|&value| value as f32).collect();
        Ok(Self {
            base,
            frequencies: Tensor::from_slice(&frequencies, [frequencies.len()], device)?,
            spatial: None,
            scale: 1.0,
            score_scale: 1.0,
            neighbors: false,
            rest: None,
            sharpness: None,
        })
    }

    /// The same on another device. Models make it only once, and each layer needs it where it is.
    pub fn to_device(&self, device: &Device) -> nn::Result<Self> {
        let other = |x: &Option<Tensor>| x.as_ref().map(|x| x.to_device(device)).transpose();
        Ok(Self {
            frequencies: self.frequencies.to_device(device)?,
            spatial: other(&self.spatial)?,
            rest: other(&self.rest)?,
            sharpness: other(&self.sharpness)?,
            ..*self
        })
    }

    /// The setting `rope_theta`
    pub fn base(&self) -> f64 {
        self.base
    }

    /// Multiplies the products of queries and keys, to make up for more positions. Only
    /// DeepSeek's attention uses it.
    pub fn score_scale(&self) -> f32 {
        self.score_scale
    }

    /// The frequencies, if a plain [`rope`] is all that [`turn_queries`](Self::turn_queries)
    /// and [`turn`](Self::turn) do.
    pub fn plain(&self, positions: &Tensor) -> Option<&Tensor> {
        let is_plain = !self.neighbors && self.rest.is_none() && self.sharpness.is_none();
        is_plain.then_some(self.frequencies(positions))
    }

    /// Whether it can turn by positions in three directions.
    pub fn is_spatial(&self) -> bool {
        self.spatial.is_some()
    }

    /// Those for positions in one direction, or in three.
    fn frequencies(&self, positions: &Tensor) -> &Tensor {
        let spatial = self.spatial.as_ref();
        let spatial = spatial.filter(|_| positions.shape().len() == 2);
        spatial.unwrap_or(&self.frequencies)
    }

    /// Multiplies queries and keys after they are turned.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// The same as [`forward`](Self::forward), for queries.
    pub fn forward_queries(&self, x: &Tensor, positions: &Tensor) -> nn::Result<Tensor> {
        self.scaled(self.turn_queries(x, positions)?)
    }

    /// `x` is `[1, heads, length, head_dim]`.
    pub fn forward(&self, x: &Tensor, positions: &Tensor) -> nn::Result<Tensor> {
        self.scaled(self.turn(x, positions)?)
    }

    /// The same as [`forward_queries`](Self::forward_queries), without [`scale`](Self::scale).
    pub fn turn_queries(&self, x: &Tensor, positions: &Tensor) -> nn::Result<Tensor> {
        let mut y = self.turn(x, positions)?;
        if let Some(factors) = &self.rest {
            y = mul(&y, &factors.cast(y.dtype())?)?;
        }
        match &self.sharpness {
            Some(factors) => mul(&y, &embedding(positions, factors)?.cast(y.dtype())?),
            None => Ok(y),
        }
    }

    /// The same as [`forward`](Self::forward), without [`scale`](Self::scale).
    pub fn turn(&self, x: &Tensor, positions: &Tensor) -> nn::Result<Tensor> {
        let frequencies = self.frequencies(positions);
        if self.neighbors {
            return rope_interleaved(x, positions, frequencies);
        }
        rope(x, positions, frequencies)
    }

    fn scaled(&self, y: Tensor) -> nn::Result<Tensor> {
        if self.scale == 1.0 {
            return Ok(y);
        }
        affine(&y, self.scale, 0.0)
    }
}

const PART: &str = "partial_rotary_factor";

const NEIGHBORS: &str = "rope_interleave";

/// How many values of each query and key turn.
fn turned(head_dim: usize, part: Option<f64>) -> Result<usize> {
    let dim = (head_dim as f64 * part.unwrap_or(1.0)) as usize;
    if dim < 2 || dim > head_dim {
        let message = format!("`{PART}` does not fit the head size");
        return Err(Error::Config(message));
    }
    Ok(dim)
}

/// How far each pair of values turns from one position to the next.
fn plain(head_dim: usize, base: f64) -> Vec<f64> {
    let power = |pair: usize| -((2 * pair) as f64) / head_dim as f64;
    (0..head_dim / 2)
        .map(|pair| base.powf(power(pair)))
        .collect()
}

/// The same frequencies for three directions. The pairs take turns: time, rows, columns, and so
/// on, until the last two have their number of pairs. All others are for time.
fn spatial(frequencies: &[f32], sections: [usize; 3]) -> Vec<f32> {
    let of_pair = |pair: usize| match pair % 3 {
        direction if pair < 3 * sections[direction] => direction,
        _ => 0,
    };
    let pairs = |direction| {
        let pairs = frequencies.iter().enumerate();
        pairs.map(move |(pair, &speed)| {
            if of_pair(pair) == direction {
                speed
            } else {
                0.0
            }
        })
    };
    (0..3).flat_map(pairs).collect()
}

/// Later positions can get sharper attention, in steps of the length that the model was
/// first trained on.
fn sharpness(settings: &mut Settings, sizes: &Sizes, device: &Device) -> Result<Option<Tensor>> {
    let Some(beta) = settings.optional::<f64>("llama_4_scaling_beta")? else {
        return Ok(None);
    };
    const STEP: &str = "original_max_position_embeddings";
    let step = settings.size(STEP)?;
    settings.default(STEP, step);
    let factor = |position| (1.0 + beta * (1.0 + (position / step) as f64).ln()) as f32;
    let factors: Vec<_> = (0..sizes.context).map(factor).collect();
    let factors = Tensor::from_slice(&factors, [sizes.context, 1], device)?;
    Ok(Some(factors))
}

/// Slower turns, for more positions than the model was first trained on. And the factors
/// for what is turned, and for the scores.
fn scaled(
    mut settings: Settings,
    head_dim: usize,
    base: f64,
    longest: usize,
) -> Result<(Vec<f64>, f64, f64)> {
    let mut frequencies = plain(head_dim, base);
    let old_name: Option<String> = settings.optional("type")?;
    let kind = settings.optional("rope_type")?.or(old_name);
    let (mut scale, mut score_scale) = (1.0, 1.0);
    match kind.as_deref() {
        None | Some("default") => {}
        Some("llama3") => {
            let factor: f64 = settings.required("factor")?;
            let low: f64 = settings.required("low_freq_factor")?;
            let high: f64 = settings.required("high_freq_factor")?;
            let context: f64 = settings.required("original_max_position_embeddings")?;
            for frequency in &mut frequencies {
                // How often this pair turns around within the old context. Slow
                // pairs get slower, fast ones stay, and others are in between.
                let turns = context * *frequency / (2.0 * PI);
                let keep = ((turns - low) / (high - low)).clamp(0.0, 1.0);
                *frequency *= keep + (1.0 - keep) / factor;
            }
        }
        Some("yarn") => {
            let factor: f64 = settings.required("factor")?;
            let context: f64 = settings.required("original_max_position_embeddings")?;
            let fast: f64 = settings.optional("beta_fast")?.unwrap_or(32.0);
            let slow: f64 = settings.optional("beta_slow")?.unwrap_or(1.0);
            let truncate = settings.optional("truncate")?.unwrap_or(true);
            let size = |scale: f64| 0.1 * scale * factor.max(1.0).ln() + 1.0;
            let part: Option<f64> = settings.optional("mscale")?;
            let all: Option<f64> = settings.optional("mscale_all_dim")?;
            score_scale = size(all.unwrap_or(0.0)).powi(2);
            let default = match (part, all) {
                (Some(part), Some(all)) if part != 0.0 && all != 0.0 => size(part) / size(all),
                _ => size(1.0),
            };
            scale = settings.optional("attention_factor")?.unwrap_or(default);

            // The pair that turns around `turns` times within the old context
            let pair = |turns: f64| {
                head_dim as f64 * (context / (turns * 2.0 * PI)).ln() / (2.0 * base.ln())
            };
            let (mut first, mut last) = (pair(fast), pair(slow));
            if truncate {
                (first, last) = (first.floor(), last.ceil());
            }
            (first, last) = (first.max(0.0), last.min(head_dim as f64 - 1.0));
            if first == last {
                last += 0.001;
            }
            for (pair, frequency) in frequencies.iter_mut().enumerate() {
                let keep = 1.0 - ((pair as f64 - first) / (last - first)).clamp(0.0, 1.0);
                *frequency *= keep + (1.0 - keep) / factor;
            }
        }
        Some("linear") => {
            let factor: f64 = settings.required("factor")?;
            for frequency in &mut frequencies {
                *frequency /= factor;
            }
        }
        // Tencent calls it dynamic, but this only changes the base.
        Some("dynamic") if settings.has("alpha") => {
            let alpha: f64 = settings.required("alpha")?;
            let dim = head_dim as f64;
            frequencies = plain(head_dim, base * alpha.powf(dim / (dim - 2.0)));
            settings.only("factor", 1.0)?;
            settings.ignore(&["beta_fast", "beta_slow", "mscale", "mscale_all_dim"]);
        }
        // This only changes texts that are longer than the model was made for, and those are
        // not possible here.
        Some("dynamic") => {
            let _: f64 = settings.required("factor")?;
            settings.only("original_max_position_embeddings", longest)?;
        }
        Some("longrope") => {
            let context: f64 = settings.required("original_max_position_embeddings")?;
            let factor = settings
                .optional("factor")?
                .unwrap_or(longest as f64 / context);
            let default = match factor {
                ..=1.0 => 1.0,
                factor => (1.0 + factor.ln() / context.ln()).sqrt(),
            };
            scale = settings.optional("attention_factor")?.unwrap_or(default);
            let long: Vec<f64> = settings.required("long_factor")?;
            let short: Vec<f64> = settings.required("short_factor")?;
            // Which factors apply depends on the length of the text. A cache cannot change
            // from one to the other, so all texts get those for the longest ones.
            let factors = if longest as f64 > context {
                long
            } else {
                short
            };
            if factors.len() != frequencies.len() {
                let message = "`long_factor` or `short_factor` does not fit the head size";
                return Err(Error::Config(message.into()));
            }
            for (frequency, factor) in frequencies.iter_mut().zip(factors) {
                *frequency /= factor;
            }
        }
        Some(other) => {
            let message = format!("`rope_type` is \"{other}\", which is not supported");
            return Err(Error::Config(message));
        }
    }
    settings.finish()?;
    Ok((frequencies, scale, score_scale))
}
