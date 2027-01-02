//! Compares a published model with Transformers, and measures its speed.
//!
//! ```text
//! python tests/reference.py real FOLDER TEXT reference.data
//! cargo run --release --features cuda --example compare FOLDER reference.data
//! ```
//!
//! The model is on all GPUs. `CUDA_VISIBLE_DEVICES=0` shows it only the first one.
//!
//! With a GGUF file as one more argument, its weights are used, and the rest is still from the
//! folder.

use std::{env, error::Error, fs, path::Path, time::Instant};

use llm::{Cache, Decoder};
use nn::{DType, Device, Pages, Sequence, Tensor, argmax, embedding};
use safetensors::SafeTensors;

const PAGE: usize = 64;
/// For how many tokens the scores are there at the same time
const ROWS: usize = 128;

struct Runner {
    decoder: Decoder,
    cache: Cache,
}

impl Runner {
    /// One step. Returns a row for each new token.
    fn step(&self, tokens: &[i32], sequences: &[Sequence]) -> llm::Result<Tensor> {
        let device = self.decoder.device();
        let pages = Pages::new(PAGE, sequences, device)?;
        let tokens = Tensor::from_slice(tokens, [tokens.len()], device)?;
        self.decoder.forward(&tokens, &pages, &self.cache)
    }

    /// One step, and the scores for the last token of each sequence
    fn last(&self, tokens: &[i32], sequences: &[Sequence]) -> llm::Result<Tensor> {
        let rows = self.step(tokens, sequences)?;
        let ends = sequences.iter().scan(0, |end, sequence| {
            *end += sequence.new as i32;
            Some(*end - 1)
        });
        let ends: Vec<_> = ends.collect();
        let ends = Tensor::from_slice(&ends, [ends.len()], self.decoder.device())?;
        self.decoder.scores(&embedding(&ends, &rows)?)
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
        ..Default::default()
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

/// Compares all scores in one type, and then measures the speed if it is the usual one.
fn check(
    (folder, file): (&str, Option<&Path>),
    dtype: DType,
    devices: &[Device],
    tokens: &[i32],
    exact: &[f32],
) -> llm::Result<()> {
    let start = Instant::now();
    let options = Decoder::options().devices(devices).dtype(dtype);
    let decoder = options.open_files(folder, file)?;
    for device in decoder.devices() {
        device.synchronize()?;
    }
    println!("{dtype}: opened in {:.1} s", start.elapsed().as_secs_f64());
    let vocabulary = decoder.vocabulary();
    let cache = |sequences: usize| {
        let positions = sequences * 3 * PAGE;
        decoder.cache(positions.max(2 * (tokens.len() + PAGE)), sequences)
    };
    // The speed test has more sequences than the comparison, if the memory is enough.
    let (sequences, cache) = if dtype == DType::F32 {
        (2, cache(2)?)
    } else if let Ok(cache) = cache(64) {
        (64, cache)
    } else {
        (8, cache(8)?)
    };
    let run = Runner { decoder, cache };

    // A long prompt first. Then it goes on with one token at a time, while
    // a second sequence joins with a shorter prompt.
    let mut difference = Difference::default();
    let mut check = |rows: Tensor, positions: &[usize]| -> llm::Result<()> {
        // All scores at once can be too large for the memory next to a large model.
        for (part, positions) in positions.chunks(ROWS).enumerate() {
            let rows = rows.slice(0, part * ROWS..part * ROWS + positions.len())?;
            let scores = run.decoder.scores(&rows)?;
            let scores = scores.cast(DType::F32)?.to_vec::<f32>()?;
            for (row, position) in scores.chunks(vocabulary).zip(positions) {
                let exact = &exact[position * vocabulary..][..vocabulary];
                difference.add(row, exact, vocabulary);
            }
        }
        Ok(())
    };
    let prompt = tokens.len() * 3 / 4;
    let positions: Vec<_> = (0..prompt).collect();
    let first = [sequence(0, 2, 0, prompt)];
    check(run.step(&tokens[..prompt], &first)?, &positions)?;
    let mut other = 0;
    for at in prompt..tokens.len() {
        let new = if other == 0 { prompt / 3 } else { 1 };
        let sequences = [sequence(0, 2, at, 1), sequence(1, 2, other, new)];
        let positions: Vec<_> = (at..at + 1).chain(other..other + new).collect();
        let step: Vec<_> = positions.iter().map(|&position| tokens[position]).collect();
        check(run.step(&step, &sequences)?, &positions)?;
        other += new;
    }
    difference.print(&format!("{dtype}"));
    if dtype != DType::BF16 {
        return Ok(()); // Only the usual type has to be fast.
    }

    let token = |i: usize| tokens[i % tokens.len()];
    for count in [1, sequences] {
        let steps = 100;
        let step = |at: usize| -> llm::Result<Vec<i32>> {
            let sequences: Vec<_> = (0..count).map(|i| sequence(i, count, at, 1)).collect();
            let new: Vec<_> = (0..count).map(|i| token(at + i)).collect();
            Ok(argmax(&run.last(&new, &sequences)?)?.to_vec()?)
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
        let scores = run.last(&new, &[sequence(0, 1, 0, length)])?;
        Ok(argmax(&scores)?.to_vec()?)
    };
    prompt()?;
    let start = Instant::now();
    for _ in 0..5 {
        prompt()?;
    }
    let speed = (5 * length) as f64 / start.elapsed().as_secs_f64();
    println!("{dtype}: a prompt of {length} tokens: {speed:.0} tokens/s");
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = env::args().skip(1).collect();
    let (folder, reference, file) = match arguments.as_slice() {
        [folder, reference] => (folder, reference, None),
        [folder, reference, file] => (folder, reference, Some(Path::new(file))),
        _ => return Err("give the folder of the model and the file from reference.py".into()),
    };
    let reference = fs::read(reference)?;
    let reference = SafeTensors::from_bytes(&reference)?;
    let tokens = reference.tensor("tokens")?.values::<i32>()?;
    let exact = reference.tensor("float32")?.values::<f32>()?;
    let gpus = (0..Device::cuda_count()).map(Device::cuda);
    let mut devices = gpus.collect::<nn::Result<Vec<_>>>()?;
    if devices.is_empty() {
        devices.push(Device::cpu());
    }
    let names: Vec<_> = devices.iter().map(Device::name).collect();
    println!("{} ({} tokens)", names.join(", "), tokens.len());

    for dtype in [DType::F32, DType::BF16] {
        match check((folder, file), dtype, &devices, &tokens, &exact) {
            Err(llm::Error::Nn(nn::Error::OutOfMemory { .. }) | llm::Error::Input(_))
                if dtype == DType::F32 =>
            {
                println!("{dtype}: larger than the memory");
            }
            result => result?,
        }
    }
    if let Ok(rounded) = reference.tensor("bfloat16") {
        let mut difference = Difference::default();
        let vocabulary = rounded.shape()[1];
        difference.add(&rounded.values::<f32>()?, &exact, vocabulary);
        difference.print("BF16 in Transformers");
    }
    Ok(())
}
