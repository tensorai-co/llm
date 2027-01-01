//! Resizing in the same way as PyTorch and Pillow, down to how they round. Models saw
//! pictures like this in training.

/// The number of colors
const COLORS: usize = 3;

/// Which pixels of a line go into one new pixel, and how much of each
struct Mix {
    first: usize,
    weights: Vec<i32>,
}

/// All new pixels of a line, with how many digits the weights have after the point
struct Line {
    mixes: Vec<Mix>,
    digits: u32,
}

/// How much the pixels around a new one count
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Filter {
    /// It can make edges sharper.
    Cubic,
    Linear,
}

impl Filter {
    /// How many pixels far it reaches
    fn reach(self) -> f64 {
        match self {
            Self::Cubic => 2.0,
            Self::Linear => 1.0,
        }
    }

    fn weight(self, at: f64) -> f64 {
        match self {
            Self::Cubic => cubic(at),
            Self::Linear => (1.0 - at.abs()).max(0.0),
        }
    }
}

/// Changes the size of a picture. `pixels` has three colors for each pixel, one row after the
/// other. Sizes are width and height.
pub(super) fn resize(pixels: &[u8], from: [usize; 2], to: [usize; 2], filter: Filter) -> Vec<u8> {
    let [width, height] = from;
    let mut pixels = std::borrow::Cow::Borrowed(pixels);
    if width != to[0] {
        let line = Line::new(width, to[0], filter);
        pixels = across(&pixels, width, &line).into();
    }
    if height != to[1] {
        let line = Line::new(height, to[1], filter);
        pixels = down(&pixels, to[0], &line).into();
    }
    pixels.into_owned()
}

/// The cubic filter of Keys with -0.5, which reaches 2 pixels far
fn cubic(at: f64) -> f64 {
    const A: f64 = -0.5;
    let at = at.abs();
    if at < 1.0 {
        ((A + 2.0) * at - (A + 3.0)) * at * at + 1.0
    } else if at < 2.0 {
        (((at - 5.0) * at + 8.0) * at - 4.0) * A
    } else {
        0.0
    }
}

impl Line {
    fn new(from: usize, to: usize, filter: Filter) -> Self {
        let scale = from as f64 / to as f64;
        // A smaller picture needs a wider filter, or fine patterns would flicker.
        let wide = scale.max(1.0);
        let reach = filter.reach() * wide;
        let weights = |index: usize| {
            let center = (index as f64 + 0.5) * scale;
            let first = (center - reach + 0.5).max(0.0) as usize;
            let end = ((center + reach + 0.5) as usize).min(from);
            let weight = |at: usize| filter.weight((at as f64 - center + 0.5) * (1.0 / wide));
            let weights: Vec<_> = (first..end).map(weight).collect();
            let total: f64 = weights.iter().sum();
            let weights: Vec<_> = weights.iter().map(|weight| weight / total).collect();
            (first, weights)
        };
        let all: Vec<(usize, Vec<f64>)> = (0..to).map(weights).collect();
        let largest = all.iter().flat_map(|(_, weights)| weights);
        let largest = largest.fold(0.0, |a: f64, &b| a.max(b));
        // As many digits as fit into 16 bits
        let fits = |digits: &u32| ((0.5 + largest * f64::from(2 << digits)) as i64) < 1 << 15;
        let digits = (0..22).take_while(fits).count() as u32;
        let round = |weight: f64| (weight * f64::from(1 << digits)).round() as i32;
        let mixes = all.into_iter().map(|(first, weights)| Mix {
            first,
            weights: weights.into_iter().map(round).collect(),
        });
        Self {
            mixes: mixes.collect(),
            digits,
        }
    }

    /// Where each sum starts, so that dropping the digits rounds it
    fn half(&self) -> i32 {
        (1 << self.digits) >> 1
    }

    fn finish(&self, sum: i32) -> u8 {
        (sum >> self.digits).clamp(0, 255) as u8
    }
}

fn across(pixels: &[u8], width: usize, line: &Line) -> Vec<u8> {
    let rows = pixels.chunks_exact(width * COLORS);
    let mut out = Vec::with_capacity(rows.len() * line.mixes.len() * COLORS);
    for row in rows {
        let (row, _) = row.as_chunks::<COLORS>();
        for mix in &line.mixes {
            let mut sums = [line.half(); COLORS];
            for (pixel, weight) in row[mix.first..].iter().zip(&mix.weights) {
                for (sum, &color) in sums.iter_mut().zip(pixel) {
                    *sum += i32::from(color) * weight;
                }
            }
            out.extend(sums.map(|sum| line.finish(sum)));
        }
    }
    out
}

fn down(pixels: &[u8], width: usize, line: &Line) -> Vec<u8> {
    let size = width * COLORS;
    let mut out = Vec::with_capacity(line.mixes.len() * size);
    let mut sums = vec![0; size];
    for mix in &line.mixes {
        sums.fill(line.half());
        for (row, weight) in pixels[mix.first * size..]
            .chunks_exact(size)
            .zip(&mix.weights)
        {
            for (sum, &color) in sums.iter_mut().zip(row) {
                *sum += i32::from(color) * weight;
            }
        }
        out.extend(sums.iter().map(|&sum| line.finish(sum)));
    }
    out
}
