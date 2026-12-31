//! Compares a published model with Transformers, and measures its speed.
//!
//! ```text
//! python tests/reference.py real FOLDER TEXT reference.data
//! cargo run --release --features cuda --example compare FOLDER reference.data
//! ```

use std::{env, error::Error, fs, time::Instant};

use llm::{Cache, Decoder};
use nn::{DType, Device, Pages, Sequence, Tensor, argmax, embedding};
use safetensors::SafeTensors;

const PAGE: usize = 64;

struct Runner {
    decoder: Decoder,
    cache: Cache,
}

impl Runner {
    /// One step. Returns the scores for all new tokens, or only for the last of
    /// each sequence.
    fn step(&self, tokens: &[i32], sequences: &[Sequence], all: bool) -> llm::Result<Tensor> {
        let device = self.decoder.device();
        let pages = Pages::new(PAGE, sequences, device)?;
        let tokens = Tensor::from_slice(tokens, [tokens.len()], device)?;
        let mut rows = self.decoder.forward(&tokens, &pages, &self.cache)?;
        if !all {
            let ends = sequences.iter().scan(0, |end, sequence| {
                *end += sequence.new as i32;
                Some(*end - 1)
            });
            let ends: Vec<_> = ends.collect();
            rows = embedding(&Tensor::from_slice(&ends, [ends.len()], device)?, &rows)?;
        }
        self.decoder.scores(&rows)
    }
}

/// Page `number` of sequence `owner`, when `count` sequences take turns.
fn sequence(owner: usize, count: usize, cached: usize, new: usize) -> Sequence {
    let pages = (0..(cached + new).div_ceil(PAGE)).map(|number| number * count + owner);
    Sequence {
        pages: pages.collect(),
        cached,
        new,
        state: owner,
    }
}

fn best(row: &[f32]) -> usize {
    (0..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

/// The differences between two tables of scores.
#[derive(Default)]
struct Difference {
    squares: f64,
    values: usize,
    same: usize,
    rows: usize,
}

impl Difference {
    fn add(&mut self, scores: &[f32], exact: &[f32], vocabulary: usize) {
        for (row, exact) in scores.chunks(vocabulary).zip(exact.chunks(vocabulary)) {
            let squares = row.iter().zip(exact).map(|(a, b)| f64::from(a - b).powi(2));
            self.squares += squares.sum::<f64>();
            self.values += row.len();
            self.same += usize::from(best(row) == best(exact));
            self.rows += 1;
        }
    }

    fn print(&self, name: &str) {
        let error = (self.squares / self.values as f64).sqrt();
        let (same, rows) = (self.same, self.rows);
        println!("{name}: same best token {same}/{rows}, average error {error:.5}");
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = env::args().skip(1).collect();
    let [folder, reference] = arguments.as_slice() else {
        return Err("give the folder of the model and the file from reference.py".into());
    };
    let reference = fs::read(reference)?;
    let reference = SafeTensors::from_bytes(&reference)?;
    let tokens = reference.tensor("tokens")?.values::<i32>()?;
    let exact = reference.tensor("float32")?.values::<f32>()?;
    let device = Device::best();
    println!("{} ({} tokens)", device.name(), tokens.len());

    for dtype in [DType::F32, DType::BF16] {
        let start = Instant::now();
        let options = Decoder::options().device(&device).dtype(dtype);
        let decoder = match options.open_files(folder, None) {
            Err(llm::Error::Nn(nn::Error::OutOfMemory { .. })) if dtype == DType::F32 => {
                println!("{dtype}: larger than the memory");
                continue;
            }
            decoder => decoder?,
        };
        device.synchronize()?;
        println!("{dtype}: opened in {:.1} s", start.elapsed().as_secs_f64());
        let vocabulary = decoder.vocabulary();
        // The speed test has more sequences than the comparison.
        let sequences = if dtype == DType::F32 { 2 } else { 64 };
        let positions = sequences * 3 * PAGE;
        let cache = decoder.cache(positions.max(2 * (tokens.len() + PAGE)), sequences)?;
        let run = Runner { decoder, cache };

        // A long prompt first. Then it goes on with one token at a time, while
        // a second sequence joins with a shorter prompt.
        let mut difference = Difference::default();
        let mut check = |scores: Tensor, positions: &[usize]| -> llm::Result<()> {
            let scores = scores.cast(DType::F32)?.to_vec::<f32>()?;
            for (row, position) in scores.chunks(vocabulary).zip(positions) {
                difference.add(
                    row,
                    &exact[position * vocabulary..][..vocabulary],
                    vocabulary,
                );
            }
            Ok(())
        };
        let prompt = tokens.len() * 3 / 4;
        let positions: Vec<_> = (0..prompt).collect();
        let first = [sequence(0, 2, 0, prompt)];
        check(run.step(&tokens[..prompt], &first, true)?, &positions)?;
        let mut other = 0;
        for at in prompt..tokens.len() {
            let new = if other == 0 { prompt / 3 } else { 1 };
            let sequences = [sequence(0, 2, at, 1), sequence(1, 2, other, new)];
            let positions: Vec<_> = (at..at + 1).chain(other..other + new).collect();
            let step: Vec<_> = positions.iter().map(|&position| tokens[position]).collect();
            check(run.step(&step, &sequences, true)?, &positions)?;
            other += new;
        }
        difference.print(&format!("{dtype}"));
        if dtype != DType::BF16 {
            continue; // Only the usual type has to be fast.
        }

        let token = |i: usize| tokens[i % tokens.len()];
        for count in [1, 64] {
            let steps = 100;
            let step = |at: usize| -> llm::Result<Vec<i32>> {
                let sequences: Vec<_> = (0..count).map(|i| sequence(i, count, at, 1)).collect();
                let new: Vec<_> = (0..count).map(|i| token(at + i)).collect();
                Ok(argmax(&run.step(&new, &sequences, false)?)?.to_vec()?)
            };
            step(0)?;
            let start = Instant::now();
            for at in 1..=steps {
                step(at)?;
            }
            let speed = (steps * count) as f64 / start.elapsed().as_secs_f64();
            println!("{dtype}: {count} sequences: {speed:.0} tokens/s");
        }
        let length = 2048;
        let new: Vec<_> = (0..length).map(token).collect();
        let prompt = || -> llm::Result<Vec<i32>> {
            let scores = run.step(&new, &[sequence(0, 1, 0, length)], false)?;
            Ok(argmax(&scores)?.to_vec()?)
        };
        prompt()?;
        let start = Instant::now();
        for _ in 0..5 {
            prompt()?;
        }
        let speed = (5 * length) as f64 / start.elapsed().as_secs_f64();
        println!("{dtype}: a prompt of {length} tokens: {speed:.0} tokens/s");
    }
    if let Ok(rounded) = reference.tensor("bfloat16") {
        let mut difference = Difference::default();
        let vocabulary = rounded.shape()[1];
        difference.add(&rounded.values::<f32>()?, &exact, vocabulary);
        difference.print("BF16 in Transformers");
    }
    Ok(())
}
