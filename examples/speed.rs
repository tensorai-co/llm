//! Measures how fast an engine is with many requests.
//!
//! `cargo run --release --features cuda,fetch --example speed -- <folder>`

use std::time::Instant;

use llm::{Decoder, Engine, Request};

/// Requests, tokens in each prompt, and new tokens for each
const LOADS: [(usize, usize, usize); 4] = [
    (1, 128, 256),
    (64, 128, 256),
    (256, 512, 128),
    (32, 2048, 1),
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let folder = std::env::args_os().nth(1).ok_or("which folder?")?;
    let start = Instant::now();
    let engine = Engine::start(Decoder::open(folder)?)?;
    let room = engine.cache_tokens();
    println!(
        "ready after {:.1?}, room for {room} tokens and {} requests at once",
        start.elapsed(),
        engine.requests_at_once()
    );

    let run = |(requests, prompt, new): (usize, usize, usize), round: usize| -> llm::Result<f64> {
        let start = Instant::now();
        let running = (0..requests).map(|request| {
            // All prompts are different.
            let token = |at| ((round * 31 + request) * 7919 + at * 104_729) % 30_000 + 1000;
            let tokens: Vec<_> = (0..prompt).map(|at| token(at) as u32).collect();
            engine.generate(Request::new(tokens).max_tokens(new))
        });
        let running = running.collect::<llm::Result<Vec<_>>>()?;
        for generation in running {
            assert_eq!(generation.wait()?.tokens.len(), new);
        }
        Ok(start.elapsed().as_secs_f64())
    };
    run((8, 64, 16), 9)?;
    for load @ (requests, prompt, new) in LOADS {
        // Short runs vary more, so the middle one of three counts.
        let mut times = [run(load, 0)?; 3];
        if times[0] < 2.0 {
            times = [times[0], run(load, 1)?, run(load, 2)?];
            times.sort_by(f64::total_cmp);
        }
        let speed = |tokens: usize| (requests * tokens) as f64 / times[1];
        println!(
            "{requests:3} x {prompt:4} + {new:3}: {:7.3} s, {:8.0} read and {:8.0} written per second",
            times[1],
            speed(prompt),
            speed(new)
        );
    }
    Ok(())
}
