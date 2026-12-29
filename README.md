# llm

Run large language models in Rust, on NVIDIA GPUs and CPUs.

**This is an early version.** It runs the model itself: token numbers go in, and
scores for the next token come out. Text, chat and many requests at once come
next. See [the plan](docs/TODO.md).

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

This continues a list of tokens, always with the most likely one:

```rust,no_run
use llm::{Decoder, nn};
use nn::{Pages, Sequence, Tensor, argmax, embedding};

fn main() -> llm::Result<()> {
    let model = Decoder::open("models/Qwen3-0.6B")?; // the first GPU, or else the CPU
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

## Test

```sh
cargo test                                 # CPU
cargo test --release --features cuda,fetch # also on a GPU
```

The tests compare tiny models with Transformers and need no downloads.
[`compare`](examples/compare.rs) does the same with a published model.

## License

[MIT](./LICENSE)
