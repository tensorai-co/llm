//! Tables that are too large for the memory of a GPU.

use std::{sync::Arc, thread};

use safetensors::{Checkpoint, Dtype};

use super::{Files, Weights, float, unsupported};
use crate::{Error, Result};

/// A table that stays in its files. Each step reads only the rows it needs, and the system
/// keeps those in memory that were used before, if there is room.
pub(crate) struct Table {
    files: Arc<Checkpoint>,
    /// The parts of the table, one after the other, and how many rows each one has
    parts: Vec<(String, usize)>,
    columns: usize,
    dtype: Dtype,
    /// Multiplies all values
    scale: f32,
}

/// The value of a code in `F8_E4M3`
fn small_float(code: u8) -> f32 {
    let (exponent, digits) = (i32::from(code >> 3 & 15), f32::from(code & 7) / 8.0);
    let value = match exponent {
        0 => digits * 2.0_f32.powi(-6),
        15 if code & 7 == 7 => f32::NAN,
        _ => (1.0 + digits) * 2.0_f32.powi(exponent - 7),
    };
    if code >> 7 == 1 { -value } else { value }
}

impl Table {
    /// The values of these rows, one after the other.
    pub fn rows(&self, rows: &[usize]) -> Result<Vec<f32>> {
        /// Rows for which another thread is worth it
        const EACH: usize = 256;
        /// Disks are fastest if they have several things to do.
        const THREADS: usize = 16;
        let mut values = vec![0.0; rows.len() * self.columns];
        let size = rows.len().div_ceil(THREADS).max(EACH);
        if rows.len() <= size {
            self.read(rows, &mut values)?;
            return Ok(values);
        }
        let pieces = rows
            .chunks(size)
            .zip(values.chunks_mut(size * self.columns));
        thread::scope(|scope| {
            let threads: Vec<_> = pieces
                .map(|(rows, values)| scope.spawn(|| self.read(rows, values)))
                .collect();
            let join = |thread: thread::ScopedJoinHandle<'_, Result<()>>| {
                thread.join().expect("reading does not panic")
            };
            threads.into_iter().try_for_each(join)
        })?;
        Ok(values)
    }

    fn read(&self, rows: &[usize], values: &mut [f32]) -> Result<()> {
        let width = self.dtype.bits() as usize / 8;
        let mut bytes = vec![0; self.columns * width];
        for (&row, values) in rows.iter().zip(values.chunks_mut(self.columns)) {
            let mut left = row;
            let part = self.parts.iter().find(|(_, count)| {
                let is_here = left < *count;
                if !is_here {
                    left -= count;
                }
                is_here
            });
            let outside = || Error::Weight(format!("the table has no row {row}"));
            let (name, _) = part.ok_or_else(outside)?;
            let start = (left * bytes.len()) as u64;
            self.files.read_part(name, start, &mut bytes)?;
            for (value, code) in values.iter_mut().zip(bytes.chunks(width)) {
                let plain = match *code {
                    [code] => small_float(code),
                    [a, b] if self.dtype == Dtype::BF16 => half::bf16::from_le_bytes([a, b]).into(),
                    [a, b] => half::f16::from_le_bytes([a, b]).into(),
                    [a, b, c, d] => f32::from_le_bytes([a, b, c, d]),
                    _ => unreachable!("`Weights::table` checks the type"),
                };
                *value = plain * self.scale;
            }
        }
        Ok(())
    }
}

impl Weights<'_> {
    /// A table of `rows` in `{name}.weight`, or in up to `most` parts with a number each. All
    /// of it stays in the files.
    pub fn table(&self, name: &str, [rows, columns]: [usize; 2], most: usize) -> Result<Table> {
        let Files::Safetensors(files) = &self.files else {
            let message = format!("the table `{name}` cannot come from a GGUF file");
            return Err(Error::Weight(message));
        };
        let whole = format!("{name}.weight");
        let names = if self.has(&whole) {
            vec![whole]
        } else {
            (0..most)
                .map(|part| format!("{name}.shard_{part}.weight"))
                .collect()
        };
        let (mut parts, mut dtype, mut found) = (Vec::new(), None, 0);
        for name in names {
            let place = self.place(&name);
            let info = files.get(&place);
            let info =
                info.ok_or_else(|| Error::Weight(format!("the weight `{name}` is missing")))?;
            let &[count, width] = &info.shape[..] else {
                return Err(Error::Weight(format!("the weight `{name}` is not a table")));
            };
            let is_known = float(info.dtype).is_some() || info.dtype == Dtype::F8_E4M3;
            if !is_known || *dtype.get_or_insert(info.dtype) != info.dtype {
                return Err(unsupported(&name, info.dtype));
            }
            if width != columns {
                let message = format!("the weight `{name}` has {width} columns, not {columns}");
                return Err(Error::Weight(message));
            }
            self.ignore(&name);
            found += count;
            parts.push((place, count));
        }
        let dtype = dtype.filter(|_| found == rows).ok_or_else(|| {
            let message = format!("the table `{name}` has {found} rows, but needs {rows}");
            Error::Weight(message)
        })?;
        let scale = match dtype {
            Dtype::F8_E4M3 => self.number(&format!("{name}.weight_scale"))?,
            _ => 1.0,
        };
        Ok(Table {
            files: files.clone(),
            parts,
            columns,
            dtype,
            scale,
        })
    }

    /// Whole numbers, for the processor
    pub fn whole_numbers(&self, name: &str, count: usize) -> Result<Vec<i64>> {
        match self.read(&[(name.to_owned(), vec![count])])? {
            (bytes, Dtype::I64) => {
                let (numbers, _) = bytes.as_chunks::<8>();
                Ok(numbers.iter().copied().map(i64::from_le_bytes).collect())
            }
            (_, dtype) => Err(unsupported(name, dtype)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::small_float;

    #[test]
    fn small_floats() {
        let found = [0x00, 0x01, 0x38, 0x39, 0xb8, 0x7e, 0x08].map(small_float);
        let expected = [0.0, 1.0 / 512.0, 1.0, 1.125, -1.0, 448.0, 1.0 / 64.0];
        assert_eq!(found, expected);
        assert!(small_float(0x7f).is_nan());
    }
}
