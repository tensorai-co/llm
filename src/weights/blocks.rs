//! The number formats of GGUF files.
//!
//! Each one splits a row into blocks of 16 or 32 small codes. A value is
//! `(code - zero) * scale`, with a scale and a zero for each block. This sorts the bits of
//! all formats into one form, which `nn` can use without unpacking the weight.

use std::{ops::Range, thread};

use gguf::Dtype;
use half::f16;
use nn::{DType, Device, Format, Quantized, Tensor};

use crate::Result;

/// The most values that share a scale, and the most in one piece of a file
const WIDTH: usize = 32;
const PIECE: usize = 256;
/// Larger zeros do not fit into `F16`.
const LARGEST_ZERO: f32 = 60_000.0;

/// Rows of a matrix, as they are in the file
pub(super) struct Rows<'a> {
    pub dtype: Dtype,
    pub bytes: &'a [u8],
    /// Where to find each row, if they are not in their usual order
    pub order: Option<&'a [usize]>,
    /// The same for the columns
    pub columns: Option<&'a [Range<usize>]>,
}

/// What is the same for all blocks of a format
struct Kind {
    bits: usize,
    /// How many values share a scale
    width: usize,
    /// The code that stands for 0, unless each block has its own one
    zero: Option<u8>,
}

fn kind(dtype: Dtype) -> Option<Kind> {
    let (bits, width, zero) = match dtype {
        Dtype::Q4_0 => (4, 32, Some(8)),
        Dtype::Q4_1 | Dtype::Q4_K => (4, 32, None),
        Dtype::Q5_0 => (5, 32, Some(16)),
        Dtype::Q5_1 | Dtype::Q5_K => (5, 32, None),
        Dtype::Q6_K => (6, 16, Some(32)),
        Dtype::Q8_0 => (8, 32, Some(128)),
        _ => return None,
    };
    Some(Kind { bits, width, zero })
}

/// Whether a weight can stay small in this format.
pub(super) fn is_known(dtype: Dtype) -> bool {
    kind(dtype).is_some()
}

/// The codes of up to [`PIECE`] values, with the scale and the zero of each 16 values
struct Piece {
    codes: [u8; PIECE],
    scales: [f32; PIECE / 16],
    zeros: [f32; PIECE / 16],
}

impl Piece {
    const EMPTY: Self = Self {
        codes: [0; PIECE],
        scales: [0.0; PIECE / 16],
        zeros: [0.0; PIECE / 16],
    };

    /// Sets block number `at` of 32 values, of which the smallest is `low`.
    fn set(&mut self, at: usize, scale: f32, low: f32) {
        let (mut scale, mut zero) = (scale, -low / scale);
        if scale == 0.0 || zero.abs() > LARGEST_ZERO {
            // All values are nearly the same.
            (scale, zero) = (-low, 1.0);
            self.codes[at * 32..(at + 1) * 32].fill(0);
        }
        self.scales[at * 2..(at + 1) * 2].fill(scale);
        self.zeros[at * 2..(at + 1) * 2].fill(zero);
    }

    /// Reads one block of the file.
    fn read(&mut self, dtype: Dtype, from: &[u8]) {
        let half = |at: usize| f16::from_le_bytes([from[at], from[at + 1]]).to_f32();
        match dtype {
            Dtype::Q4_0 | Dtype::Q4_1 | Dtype::Q5_0 | Dtype::Q5_1 => {
                let has_low = matches!(dtype, Dtype::Q4_1 | Dtype::Q5_1);
                let from = &from[if has_low { 4 } else { 2 }..];
                let (high, codes) = match dtype {
                    Dtype::Q5_0 | Dtype::Q5_1 => from.split_at(4),
                    _ => (&[][..], from),
                };
                for (i, both) in codes.iter().enumerate() {
                    self.codes[i] = both & 15;
                    self.codes[16 + i] = both >> 4;
                }
                for (i, bits) in high.iter().enumerate() {
                    for k in 0..8 {
                        self.codes[i * 8 + k] |= (bits >> k & 1) << 4;
                    }
                }
                let zero = kind(dtype).and_then(|kind| kind.zero);
                match zero {
                    Some(zero) => {
                        self.scales[..2].fill(half(0));
                        self.zeros[..2].fill(f32::from(zero));
                    }
                    None => self.set(0, half(0), half(2)),
                }
            }
            Dtype::Q8_0 => {
                for (code, from) in self.codes.iter_mut().zip(&from[2..]) {
                    *code = from ^ 128;
                }
                self.scales[..2].fill(half(0));
                self.zeros[..2].fill(128.0);
            }
            Dtype::Q4_K | Dtype::Q5_K => {
                let (scale, low) = (half(0), half(2));
                let sizes = &from[4..16];
                let (high, codes) = from[16..].split_at(from.len() - 16 - PIECE / 2);
                for (i, both) in codes.iter().enumerate() {
                    let at = i / 32 * 64 + i % 32;
                    self.codes[at] = both & 15;
                    self.codes[at + 32] = both >> 4;
                }
                for (i, bits) in high.iter().enumerate() {
                    for block in 0..8 {
                        self.codes[block * 32 + i] |= (bits >> block & 1) << 4;
                    }
                }
                for block in 0..8 {
                    // The last four blocks have their highest bits with the first four.
                    let size = |start: usize, shift: usize| match block {
                        0..4 => sizes[start + block] & 63,
                        _ => {
                            let low = sizes[4 + block] >> shift & 15;
                            low | sizes[start + block - 4] >> 6 << 4
                        }
                    };
                    let scale = scale * f32::from(size(0, 0));
                    self.set(block, scale, -low * f32::from(size(4, 4)));
                }
            }
            Dtype::Q6_K => {
                let (low, rest) = from.split_at(128);
                let (high, sizes) = rest.split_at(64);
                for (i, code) in self.codes.iter_mut().enumerate() {
                    let (half, quarter, at) = (i / 128, i % 128 / 32, i % 32);
                    let both = low[half * 64 + quarter % 2 * 32 + at];
                    let bits = high[half * 32 + at] >> (quarter * 2) & 3;
                    *code = both >> (quarter / 2 * 4) & 15 | bits << 4;
                }
                let scale = half(from.len() - 2);
                for (to, &size) in self.scales.iter_mut().zip(sizes) {
                    *to = scale * f32::from(size as i8);
                }
                self.zeros.fill(32.0);
            }
            _ => unreachable!("`kind` knows the same formats"),
        }
    }
}

/// One row, with a scale and a zero for each 16 values
struct Row {
    codes: Vec<u8>,
    scales: Vec<f32>,
    zeros: Vec<f32>,
}

impl Row {
    fn new(length: usize) -> Self {
        Self {
            codes: vec![0; length],
            scales: vec![0.0; length.div_ceil(16)],
            zeros: vec![0.0; length.div_ceil(16)],
        }
    }

    /// Reads row number `at`. `spare` is as long as this one.
    fn read(&mut self, rows: &Rows, at: usize, spare: &mut Self) {
        let length = self.codes.len();
        let size = rows.dtype.block_elements() as usize;
        let bytes = rows.dtype.block_bytes() as usize;
        let row = length / size * bytes;
        let at = rows.order.map_or(at, |order| order[at]);
        let from = &rows.bytes[at * row..(at + 1) * row];
        let to = if rows.columns.is_some() {
            &mut *spare
        } else {
            &mut *self
        };
        let mut piece = Piece::EMPTY;
        for (i, from) in from.chunks_exact(bytes).enumerate() {
            piece.read(rows.dtype, from);
            let start = i * size;
            to.codes[start..start + size].copy_from_slice(&piece.codes[..size]);
            let blocks = start / 16..(start + size) / 16;
            to.scales[blocks.clone()].copy_from_slice(&piece.scales[..size / 16]);
            to.zeros[blocks].copy_from_slice(&piece.zeros[..size / 16]);
        }
        let mut start = 0;
        for range in rows.columns.into_iter().flatten() {
            let end = start + range.len();
            self.codes[start..end].copy_from_slice(&spare.codes[range.clone()]);
            let (to, from) = (start / 16..end / 16, range.start / 16..range.end / 16);
            self.scales[to.clone()].copy_from_slice(&spare.scales[from.clone()]);
            self.zeros[to].copy_from_slice(&spare.zeros[from]);
            start = end;
        }
    }
}

/// Splits `count` rows of `size` values each among several threads.
fn threads(count: usize, size: usize) -> usize {
    let most = thread::available_parallelism().map_or(1, usize::from);
    most.min(count * size / (1 << 18)).clamp(1, 16)
}

/// A matrix, or a stack of them, with the rows of all parts one after the other. `shape`
/// is `[out, in]` or `[matrices, out, in]`. All formats have to be [known](is_known).
pub(super) fn quantized(parts: &[Rows], shape: &[usize], device: &Device) -> Result<Quantized> {
    let columns = shape[shape.len() - 1];
    let kinds: Vec<_> = parts.iter().filter_map(|part| kind(part.dtype)).collect();
    let width = kinds.iter().map(|kind| kind.width).min().unwrap_or(WIDTH);
    let bits = if kinds.iter().all(|kind| kind.bits == 4) {
        4
    } else {
        8
    };
    // With one zero for a whole part, the codes can count from there.
    let has_zeros = kinds.iter().any(|kind| kind.zero.is_none());
    // Where to find each row
    let rows = parts.iter().enumerate();
    let rows =
        rows.flat_map(|(index, part)| (0..rows_of(part, columns)).map(move |at| (index, at)));
    let rows: Vec<_> = rows.collect();

    let (row_bytes, blocks) = (columns * bits / 8, columns / width);
    let mut codes = vec![0_u8; rows.len() * row_bytes];
    let mut scales = vec![0_f32; rows.len() * blocks];
    let mut zeros = vec![0_f32; if has_zeros { scales.len() } else { 0 }];
    let each = rows.len().div_ceil(threads(rows.len(), columns)).max(1);
    thread::scope(|scope| {
        let mut zeros = zeros.chunks_mut((each * blocks).max(1));
        let codes = codes.chunks_mut((each * row_bytes).max(1));
        let scales = scales.chunks_mut((each * blocks).max(1));
        for ((rows, codes), scales) in rows.chunks(each).zip(codes).zip(scales) {
            let mut zeros = zeros.next();
            let kinds = &kinds;
            scope.spawn(move || {
                let (mut row, mut spare) = (Row::new(columns), Row::new(columns));
                for (i, &(part, at)) in rows.iter().enumerate() {
                    row.read(&parts[part], at, &mut spare);
                    if !has_zeros {
                        let zero = kinds[part].zero.unwrap_or(0);
                        row.codes
                            .iter_mut()
                            .for_each(|code| *code = code.wrapping_sub(zero));
                    }
                    let to = &mut codes[i * row_bytes..(i + 1) * row_bytes];
                    if bits == 8 {
                        to.copy_from_slice(&row.codes);
                    } else {
                        for (to, both) in to.iter_mut().zip(row.codes.as_chunks::<2>().0) {
                            *to = both[0] & 15 | both[1] << 4;
                        }
                    }
                    let place = i * blocks..(i + 1) * blocks;
                    let from = row.scales.iter().step_by(width / 16);
                    for (to, from) in scales[place.clone()].iter_mut().zip(from) {
                        *to = *from;
                    }
                    if let Some(zeros) = &mut zeros {
                        let from = row.zeros.iter().step_by(width / 16);
                        for (to, from) in zeros[place].iter_mut().zip(from) {
                            *to = *from;
                        }
                    }
                }
            });
        }
    });

    let (format, dtype) = match (bits, has_zeros) {
        (4, true) => (Format::U4, DType::U8),
        (4, false) => (Format::I4, DType::U8),
        (_, true) => (Format::U8, DType::U8),
        (_, false) => (Format::I8, DType::I8),
    };
    let with = |last| [&shape[..shape.len() - 1], &[last]].concat();
    let codes = Tensor::from_bytes(&codes, dtype, with(row_bytes), device)?;
    // `F16` has the most digits for numbers that are not much smaller than 1.
    let largest = scales
        .iter()
        .fold(0_f32, |most, scale| most.max(scale.abs()));
    let largest = if largest > 0.0 { largest } else { 1.0 };
    scales.iter_mut().for_each(|scale| *scale /= largest);
    let small = |values: &[f32]| -> nn::Result<Tensor> {
        Tensor::from_slice(values, with(blocks), device)?.cast(DType::F16)
    };
    let weight = Quantized::new(format, codes, small(&scales)?, [1, width])?;
    let weight = weight.with_multiplier(largest);
    if has_zeros {
        return Ok(weight.with_zeros(small(&zeros)?)?);
    }
    Ok(weight)
}

fn rows_of(part: &Rows, columns: usize) -> usize {
    let bytes = part.dtype.byte_len(&[columns as u64]).unwrap_or(0);
    part.bytes.len().checked_div(bytes as usize).unwrap_or(0)
}

/// All values of a weight with this many in each row.
pub(super) fn values(part: &Rows, columns: usize) -> Vec<f32> {
    let count = rows_of(part, columns);
    let mut values = vec![0_f32; count * columns];
    let each = count.div_ceil(threads(count, columns)).max(1);
    thread::scope(|scope| {
        for (index, values) in values.chunks_mut((each * columns).max(1)).enumerate() {
            scope.spawn(move || {
                let (mut row, mut spare) = (Row::new(columns), Row::new(columns));
                for (i, values) in values.chunks_exact_mut(columns).enumerate() {
                    row.read(part, index * each + i, &mut spare);
                    for (at, to) in values.iter_mut().enumerate() {
                        let code = f32::from(row.codes[at]);
                        *to = (code - row.zeros[at / 16]) * row.scales[at / 16];
                    }
                }
            });
        }
    });
    values
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes that look random, but with scales that are normal numbers
    fn file(dtype: Dtype, rows: usize, columns: usize) -> Vec<u8> {
        let (size, count) = (
            dtype.block_bytes() as usize,
            dtype.block_elements() as usize,
        );
        let mut state = 1_u32;
        let mut bytes: Vec<u8> = (0..rows * columns / count * size)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        for (i, block) in bytes.chunks_exact_mut(size).enumerate() {
            let half = |value: f32| f16::from_f32(value).to_le_bytes();
            let (scale, low) = (half(0.01 + i as f32 * 0.001), half(0.02));
            match dtype {
                Dtype::Q6_K => block[size - 2..].copy_from_slice(&scale),
                Dtype::Q4_K | Dtype::Q5_K => block[..4].copy_from_slice(&[scale, low].concat()),
                Dtype::Q4_1 | Dtype::Q5_1 => {
                    block[..4].copy_from_slice(&[scale, half(-0.1)].concat());
                }
                _ => block[..2].copy_from_slice(&scale),
            }
        }
        bytes
    }

    fn rows(dtype: Dtype, bytes: &[u8]) -> Rows<'_> {
        Rows {
            dtype,
            bytes,
            order: None,
            columns: None,
        }
    }

    const ALL: [Dtype; 8] = [
        Dtype::Q4_0,
        Dtype::Q4_1,
        Dtype::Q5_0,
        Dtype::Q5_1,
        Dtype::Q8_0,
        Dtype::Q4_K,
        Dtype::Q5_K,
        Dtype::Q6_K,
    ];

    #[track_caller]
    fn assert_close(found: &[f32], expected: &[f32]) {
        assert_eq!(found.len(), expected.len());
        for (at, (found, expected)) in found.iter().zip(expected).enumerate() {
            let difference = (found - expected).abs();
            assert!(
                difference < 2e-3 * (1.0 + expected.abs()),
                "{at}: {found} {expected}"
            );
        }
    }

    /// The small form has the same values, also with several formats in one weight.
    #[test]
    fn small_weights_have_the_same_values() {
        let device = Device::cpu();
        for first in ALL {
            for second in ALL {
                let files = [file(first, 3, 512), file(second, 5, 512)];
                let parts = [rows(first, &files[0]), rows(second, &files[1])];
                let weight = quantized(&parts, &[8, 512], &device).unwrap();
                let found = weight.dequantize(DType::F32).unwrap().to_vec().unwrap();
                let expected = parts.map(|part| values(&part, 512)).concat();
                assert_close(&found, &expected);
            }
        }
    }

    /// Values that were read with `gguf-py`, the reference for the format
    #[test]
    fn reads_the_same_values_as_the_reference() {
        for (dtype, expected) in REFERENCE {
            let bytes = file(dtype, 1, 256);
            let found = values(&rows(dtype, &bytes), 256);
            let picked: Vec<_> = found.iter().step_by(37).copied().collect();
            assert_close(&picked, &expected);
        }
    }

    #[test]
    fn puts_rows_and_columns_in_order() {
        let bytes = file(Dtype::Q4_K, 2, 512);
        let plain = values(&rows(Dtype::Q4_K, &bytes), 512);
        let columns = [128..512, 0..128];
        let part = Rows {
            order: Some(&[1, 0]),
            columns: Some(&columns),
            ..rows(Dtype::Q4_K, &bytes)
        };
        let found = values(&part, 512);
        assert_eq!(found[..384], plain[512 + 128..]);
        assert_eq!(found[384..512], plain[512..640]);
        assert_eq!(found[512..896], plain[128..512]);
        let weight = quantized(&[part], &[2, 512], &Device::cpu()).unwrap();
        assert_close(
            &weight.dequantize(DType::F32).unwrap().to_vec().unwrap(),
            &found,
        );
    }

    #[rustfmt::skip]
    const REFERENCE: [(Dtype, [f32; 7]); 8] = [
        (Dtype::Q4_0, [-0.070015, -0.033005, -0.012001, -0.052002, 0.084, -0.059998, -0.128052]),
        (Dtype::Q4_1, [0.02005, -0.099976, -0.051971, 0.095032, 0.068024, 0.125015, -0.019943]),
        (Dtype::Q5_0, [0.060013, 0.121017, 0.180016, 0.078003, -0.125999, -0.194992, 0.048019]),
        (Dtype::Q5_1, [-0.059967, 0.054047, -0.075974, -0.034973, -0.057976, 0.080017, 0.332199]),
        (Dtype::Q8_0, [-1.270271, -0.077011, -1.128098, 1.495056, 0.853996, 0.224991, 1.424576]),
        (Dtype::Q4_K, [1.360291, -0.400085, 0.480103, 0.380081, 0.310066, -0.680145, 3.820816]),
        (Dtype::Q5_K, [0.760162, 5.001068, 1.50032, 1.360291, 1.220261, 5.261124, 17.623764]),
        (Dtype::Q6_K, [-11.482452, -13.20282, 11.642487, -2.100449, -6.511391, -0.56012, -26.73571]),
    ];
}
