use std::f64::consts::PI;

use nn::{Device, Tensor, affine, rope};

use crate::{
    Error, Result,
    config::{Settings, Sizes},
};

/// Rotary position embeddings: queries and keys are turned by an angle that
/// grows with their position.
#[derive(Clone)]
pub(crate) struct Rope {
    frequencies: Tensor,
    /// Multiplies the result
    scale: f32,
}

impl Rope {
    /// From the old or the new form of these settings.
    pub fn read(settings: &mut Settings, sizes: &Sizes, device: &Device) -> Result<Self> {
        let mut base: Option<f64> = settings.optional("rope_theta")?;
        // Some models turn only the first part of each query and key.
        const PART: &str = "partial_rotary_factor";
        let mut part: Option<f64> = settings.optional(PART)?;
        let mut scaling = None;
        for name in ["rope_scaling", "rope_parameters"] {
            if let Some(mut group) = settings.group(name)? {
                base = group.optional("rope_theta")?.or(base);
                part = group.optional(PART)?.or(part);
                // Pictures have a position in each of three directions. For text, all
                // three are the same, so it does not matter how they are mixed.
                group.ignore(&["mrope_section", "mrope_interleaved"]);
                scaling = Some(group);
            }
        }
        let base = base.ok_or_else(|| Error::Config("`rope_theta` is missing".into()))?;
        let dim = (sizes.head_dim as f64 * part.unwrap_or(1.0)) as usize;
        if dim < 2 || dim > sizes.head_dim {
            return Err(Error::Config(format!(
                "`{PART}` does not fit the head size"
            )));
        }
        let (frequencies, scale) = match scaling {
            Some(scaling) => scaled(scaling, dim, base)?,
            None => (plain(dim, base), 1.0),
        };
        let frequencies: Vec<_> = frequencies.into_iter().map(|value| value as f32).collect();
        Ok(Self {
            frequencies: Tensor::from_slice(&frequencies, [frequencies.len()], device)?,
            scale: scale as f32,
        })
    }

    pub fn device(&self) -> &Device {
        self.frequencies.device()
    }

    /// `x` is `[1, heads, length, head_dim]`.
    pub fn forward(&self, x: &Tensor, positions: &Tensor) -> nn::Result<Tensor> {
        let y = rope(x, positions, &self.frequencies)?;
        if self.scale == 1.0 {
            return Ok(y);
        }
        affine(&y, self.scale, 0.0)
    }
}

/// How far each pair of values turns from one position to the next.
fn plain(head_dim: usize, base: f64) -> Vec<f64> {
    let power = |pair: usize| -((2 * pair) as f64) / head_dim as f64;
    (0..head_dim / 2)
        .map(|pair| base.powf(power(pair)))
        .collect()
}

/// Slower turns, for more positions than the model was first trained on.
fn scaled(mut settings: Settings, head_dim: usize, base: f64) -> Result<(Vec<f64>, f64)> {
    let mut frequencies = plain(head_dim, base);
    let old_name: Option<String> = settings.optional("type")?;
    let kind = settings.optional("rope_type")?.or(old_name);
    let mut scale = 1.0;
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
            let default = if factor > 1.0 {
                0.1 * factor.ln() + 1.0
            } else {
                1.0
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
        Some(other) => {
            let message = format!("`rope_type` is \"{other}\", which is not supported");
            return Err(Error::Config(message));
        }
    }
    settings.finish()?;
    Ok((frequencies, scale))
}
