# llm

Run large language models in Rust, on NVIDIA GPUs and CPUs.

**This is an early version.** It runs many requests at once, but only with token
numbers: they go in, and new ones come out. Text and chat come next. See
[the plan](docs/TODO.md).

## What is llm?

A language model reads text as a list of numbers, called tokens, and predicts
which token comes next. `llm` opens a model folder, as published on Hugging Face,
and runs it. No Python is needed.

It builds on two smaller libraries:

- [`safetensors`](https://github.com/tensorai-co/safetensors) reads the files.
- [`nn`](https://github.com/tensorai-co/nn) does the math, with the fastest
  version for each GPU.
- [`hf`](https://github.com/tensorai-co/hf) finds and downloads models. It is
  optional. Without it, `llm` never uses the network.

## Install

```toml
[dependencies]
tensorai-llm = { git = "https://github.com/tensorai-co/llm", features = ["cuda", "fetch"] }
```

In code, the library is called `llm`. It needs Rust 1.88 or later. Without
features it runs on the CPU only.

| Feature | What it adds |
|---|---|
| `cuda` | NVIDIA GPUs, from Turing (RTX 20, T4) on |
| `fetch` | Downloads NVIDIA's compiler during the build if none is installed |
| `hf` | Downloads models from Hugging Face by their name. Needs Rust 1.95 |

The [README of `nn`](https://github.com/tensorai-co/nn#install) says more about
the first two.

## Use it

An `Engine` runs any number of requests with one model:

```rust,no_run
use llm::{Decoder, Engine, Request};

fn main() -> llm::Result<()> {
    let model = Decoder::open("models/Qwen3-0.6B")?; // the first GPU, or else the CPU
    let engine = Engine::start(model)?;

    let prompt = [785, 6722, 315, 9625, 374]; // "The capital of France is"
    let request = Request::new(prompt).max_tokens(20).temperature(0.6).top_p(0.95);
    for token in engine.generate(request)? {
        println!("{}", token?); // as soon as it is there
    }
    Ok(())
}
```

- **Many requests:** `generate` does not wait, and works from any thread. New
  requests join the ones that are already running. This is much faster than one
  after the other.
- **Async code:** `recv().await` gives the next token, with any runtime.
- **Stopping:** a request ends after `max_tokens`, after one of its `stop` tokens,
  or when you drop it.
- **Memory:** the engine uses 90% of the GPU's memory. What the model does not need
  becomes the cache. If it gets full, the newest requests wait and continue later.
  `Engine::options()` changes this.

### One step at a time

`Decoder` is the model without the engine. You decide what each step does, and get
the scores of all tokens. This always takes the most likely one:

```rust,no_run
use llm::{Decoder, nn};
use nn::{Pages, Sequence, Tensor, argmax, embedding};

fn main() -> llm::Result<()> {
    let model = Decoder::open("models/Qwen3-0.6B")?;
    let device = model.device();
    let cache = model.cache(256)?; // room for 256 tokens

    let mut new = vec![785, 6722, 315, 9625, 374]; // "The capital of France is"
    let mut cached = 0;
    for _ in 0..20 {
        // One sequence that uses the whole cache, as a single page
        let sequence = Sequence { pages: vec![0], cached, new: new.len() };
        let pages = Pages::new(256, &[sequence], device)?;
        let tokens = Tensor::from_slice(&new, [new.len()], device)?;
        let rows = model.forward(&tokens, &pages, &cache)?;

        // Only the last row is needed to choose the next token.
        let last = Tensor::from_slice(&[new.len() as i32 - 1], [1], device)?;
        let scores = model.scores(&embedding(&last, &rows)?)?;
        cached += new.len();
        new = argmax(&scores)?.to_vec()?;
        println!("{}", new[0]);
    }
    Ok(())
}
```

One step can run many sequences of different lengths. Each one has its own pages
in the cache, and sequences that start the same way can share pages.

### Models by name

With the feature `hf`, a name is enough. The model is downloaded the first time:

```rust,ignore
let model = Decoder::from_hf("Qwen/Qwen3-0.6B")?;
```

For the models [below](#models) that were compared with Transformers, this gets
exactly the version that was compared. `Qwen/Qwen3-0.6B@main` gets the newest one.

By default, a model runs in `BF16`. `Decoder::options()` changes the type and the
device.

## Models

| Model | `model_type` |
|---|---|
| gpt-oss, with weights in MXFP4 | `gpt_oss` |
| Llama 1 to 3, and others with the same layout | `llama` |
| Qwen3 | `qwen3` |
| Qwen3 with experts, also in FP8 | `qwen3_moe` |

[MODELS.md](docs/MODELS.md) links to the published models that were compared with
Transformers, and shows how close the results are. In code, the same list is
`llm::MODELS`.

Only original models from the companies and labs that made them are added.
Fine-tuned versions usually work too, because they have the same `model_type`.

If a model has a setting or a weight that `llm` does not know, it does not open,
and the error says why. Running a model slightly wrong is worse than not running
it.

## Speed

Seconds until all requests are done, on an NVIDIA L40S. Lower is better.

| Model | Requests × prompt tokens | `llm` | vLLM | llama.cpp |
|---|---|---|---|---|
| Qwen3-0.6B | 1 × 128, writes 256 | 0.83 | 0.68 | 0.79 |
| | 64 × 128, writes 256 | 1.66 | 1.47 | 3.10 |
| | 256 × 512, writes 128 | 4.60 | 4.45 | 11.85 |
| | 32 × 2048, writes 1 | 0.57 | 0.51 | 1.89 |
| R1-Distill-Llama-8B | 1 × 128, writes 256 | 5.62 | 5.44 | 5.64 |
| | 64 × 128, writes 256 | 8.18 | 7.66 | 14.92 |
| | 256 × 512, writes 128 | 19.45 | 17.60 | 23.22 |
| | 32 × 2048, writes 1 | 5.22 | 5.37 | 6.29 |
| gpt-oss-20b | 1 × 128, writes 256 | 2.32 | 1.63 | 1.90 |
| | 64 × 128, writes 256 | 9.46 | 5.10 | 6.87 |
| | 256 × 512, writes 128 | 21.32 | 8.94 | 16.45 |
| | 32 × 2048, writes 1 | 6.18 | 2.80 | 4.62 |

- **Same work for all:** prompts of the same lengths, always the most likely token,
  `BF16`, and no prompt that starts like another. gpt-oss-20b keeps its 4-bit
  weights.
- **Versions:** vLLM 0.36.0, and llama.cpp at commit `4ce0974` with its
  `llama-batched-bench` and GGUF files from Unsloth.
- **Models with experts,** such as gpt-oss, are still slower here than in the other
  two. [The plan](docs/TODO.md) says why.
- **Starting** is not included. It takes 1 to 16 seconds here.

[`speed`](examples/speed.rs) measures this on your own GPU.

## Test

```sh
cargo test                                 # CPU
cargo test --release --features cuda,fetch # also on a GPU
```

The tests compare tiny models with Transformers and need no downloads.
[`compare`](examples/compare.rs) does the same with a published model.

## License

[MIT](./LICENSE)
