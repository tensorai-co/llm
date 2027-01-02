# llm

Run large language models in Rust, on NVIDIA GPUs and CPUs.

```rust,no_run
use llm::Model;

fn main() -> llm::Result<()> {
    llm::download("qwen3.5:4b")?; // only the first time
    let model = Model::open("qwen3.5:4b")?;
    let reply = model.chat("Why is the sky blue?").wait()?;
    println!("{}", reply.text());
    Ok(())
}
```

It chats, calls your functions, answers with JSON that follows a schema, reads pictures, and runs
many requests at once. **This is an early version,** and [the plan](docs/TODO.md) shows what comes
next.

## What is llm?

A language model reads text as a list of numbers, called tokens, and predicts
which token comes next. `llm` has a fixed [list of open models](docs/publishers/README.md), and
runs them by their name. No Python is needed.

It builds on smaller libraries:

- [`safetensors`](https://github.com/tensorai-co/safetensors) and
  [`gguf`](https://github.com/tensorai-co/gguf) read the files.
- [`tokenizer`](https://github.com/tensorai-co/tokenizer) turns text into tokens, and
  back.
- [`nn`](https://github.com/tensorai-co/nn) does the math, with the fastest
  version for each GPU.
- [`hf`](https://github.com/tensorai-co/hf) downloads the files.

## Install

```toml
[dependencies]
tensorai-llm = { git = "https://github.com/tensorai-co/llm", features = ["cuda", "fetch"] }
```

In code, the library is called `llm`. It needs Rust 1.95 or later. Without
features it runs on the CPU only.

| Feature | What it adds |
|---|---|
| `cuda` | NVIDIA GPUs, from Turing (RTX 20, T4) on |
| `fetch` | Downloads NVIDIA's compiler during the build if none is installed |
| `schemars` | Makes schemas from Rust types: `request.output::<City>()` and `Tool::of::<Place>` |

The [README of `nn`](https://github.com/tensorai-co/nn#install) says more about
both.

## Use it

### Pick a model

A name is `model:size@version`. The version says how small the numbers are:

| Size | Version | |
|---|---|---|
| Original | `bf16`, and sometimes another one | As the publisher has released it |
| 8 bits | `fp8` or `q8_0` | Half the size, and nearly the same answers |
| 4 bits | `q4_0` or `q4_k_m` | About a third of the size, and a bit less exact |

```rust,no_run
use llm::Model;

fn main() -> llm::Result<()> {
    llm::download("gemma4:e4b")?; // the original
    llm::download("qwen3.6:27b@q4_k_m")?; // 4 bits, for a smaller GPU
    llm::download("gpt-oss:20b")?;

    let model = Model::open("gemma4:e4b")?;
    println!("{}", model.chat("Why is the sky blue?").wait()?.text());
    Ok(())
}
```

Without a version, you get the original, or the one with 8 bits if the original has more
than 24 GB. Every name stands for the same exact files on every computer. A name that is not in the
list is an error, which says what similar ones are called. `llm::catalog` has the whole list, with
the size of each version. It can also delete a model with `Entry::remove`, and
keep the models in another folder with `set_folder`.

Only `llm::download` uses the network. `Model::open` runs a model that is already on this computer,
on the first GPU, or else on the CPU. Open a model once and share it: clones are cheap, and any
thread can use them. Requests that arrive together run together, which is much faster
than one after the other.

### Show the answer as it is written

```rust,no_run
use llm::{Event, Message, Model};

fn main() -> llm::Result<()> {
    let model = Model::open("qwen3.5:4b")?;
    let messages = [
        Message::system("Answer in one sentence."),
        Message::user("Why is the sky blue?"),
    ];

    for event in model.chat(messages).max_tokens(500).stream()? {
        match event? {
            Event::Reasoning(_) => {} // what the model thinks before it answers
            Event::Text(text) => print!("{text}"),
            Event::Done(summary) => println!("\n{} tokens", summary.tokens),
            _ => {}
        }
    }
    Ok(())
}
```

Dropping the stream cancels the request. To continue a chat, add `reply.message()` and
the next question to the messages.

### Use tools

Describe a function, and the model says when to call it. Your app runs it, and goes on with the
chat:

```rust,no_run
use llm::{Message, Model, Tool};
use serde_json::json;

fn main() -> llm::Result<()> {
    let model = Model::open("qwen3.5:4b")?;
    let weather = Tool::new("get_weather")
        .description("The weather in a city")
        .parameters(json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"],
        }));

    let mut chat = vec![Message::user("Is it warm in Paris?")];
    let reply = model.chat(&chat).tools([weather.clone()]).wait()?;
    chat.push(reply.message());
    for call in reply.tool_calls() {
        println!("{} with {}", call.name, call.arguments);
        chat.push(Message::tool(&call.id, "24 °C"));
    }
    println!("{}", model.chat(&chat).tools([weather]).wait()?.text());
    Ok(())
}
```

Each model writes calls in its own form. `llm` knows it from the model's chat template, so there is
nothing to set up. `tool_choice` can demand a call, and the arguments of a `strict` tool always
follow its schema.

### Get JSON that follows a schema

```rust,no_run
use llm::Model;
use serde_json::json;

#[derive(Debug, serde::Deserialize)]
struct City {
    name: String,
    people: u64,
}

fn main() -> llm::Result<()> {
    let model = Model::open("qwen3.5:4b")?;
    let schema = json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "people": { "type": "integer", "minimum": 0 },
        },
        "required": ["name", "people"],
        "additionalProperties": false,
    });
    let question = "What is the capital of Japan, and how many people live there?";
    let city: City = model.chat(question).json_schema(schema).wait()?.parse()?;
    println!("{city:?}");
    Ok(())
}
```

At each step, the model can only choose tokens that still fit. This works with every model, and only
reasoning is free. A rule that `llm` does not know is an error.

### Ask about pictures

```rust,no_run
use llm::{Image, Message, Model};

fn main() -> llm::Result<()> {
    let model = Model::open("ministral3:3b")?;
    let photo = Image::open("cat.jpg")?;
    let reply = model.chat(Message::user("What is this?").image(photo)).wait()?;
    println!("{}", reply.text());
    Ok(())
}
```

`Image` opens JPEG, PNG, WebP and GIF files, and `Image::from_bytes` the contents of one.

### What a model can do

`model.capabilities()` and `model.input_modalities()` say it, and so does `llm::catalog` before a
model is downloaded:

| Name | | Models |
|---|---|---|
| `tools` | Asks for a function, and reads the result | 142 |
| `reasoning` | Thinks before it answers | 107 |
| `structured_outputs` | Follows a JSON schema | All |
| `image` | Reads pictures | 24 |

Asking for anything else is `Error::Unsupported`, before the model starts:
`smollm2:1.7b cannot use tools`.

### In async code

The same calls work with `await`, and need no particular runtime.

```rust,no_run
use llm::{Event, Model};

async fn answer(model: &Model) -> llm::Result<String> {
    let reply = model.chat("Why is the sky blue?").await?;
    Ok(reply.into_text())
}

async fn print(model: &Model) -> llm::Result<()> {
    let mut events = model.chat("Tell me a story.").stream()?;
    while let Some(event) = events.recv().await {
        if let Event::Text(text) = event? {
            print!("{text}");
        }
    }
    Ok(())
}
```

### Settings

| | |
|---|---|
| `max_tokens(500)` | The most new tokens, with reasoning |
| `temperature(0.6)`, `top_k(20)`, `top_p(0.95)`, `min_p(0.1)` | How much is left to chance |
| `seed(7)` | Makes the choices repeatable |
| `stop(["\n\n"])` | Ends the answer before any of these words |
| `reasoning_effort(ReasoningEffort::None)` | How much it thinks before it answers |
| `template_value("tone", "short")` | A value for the model's chat template, if it has more |

Without them, the model runs as its publisher recommends in `generation_config.json`.
`Model::options()` chooses the device, the type and the memory. By default, a model runs
in `BF16` and uses up to 90% of the GPU's memory. What the model does not need becomes the
cache. If it gets full, the newest requests wait and continue later.

A model that is too large for one GPU can use several:

```rust,no_run
use llm::{Model, nn::Device};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpus = [Device::cuda(0)?, Device::cuda(1)?];
    let model = Model::options().devices(&gpus).open("qwen3.5:27b")?;
    Ok(())
}
```

Each GPU gets some of the layers, as many as its free memory has room for. They work one after the
other, so this gives more memory, but not more speed. The first one also has everything besides the
layers. The layers of Dory, Dory 2, HRM-Text, Inkling 2 with loops and Sage NCP stay together on it, and need at most 20 GB.

### Text from users

Chats are written with control tokens such as `<|im_start|>`, which say who is speaking.
In `llm`, nothing in a message can become such a token, so nobody can add a message in the
name of somebody else. Transformers, for example, does not prevent that by default.

It does not make a model careful. It still reads everything a user writes, and may follow
instructions that you did not expect.

### Without a chat

`model.complete("Once upon a time")` continues a text as it is. This is for models that
were not trained to chat.

## Below Model

There are three levels, each built on the next.

| Type | In | Out |
|---|---|---|
| `Model` | Messages with text and pictures | Text, reasoning and calls |
| `Engine` | Token numbers | Token numbers |
| `Decoder` | One batch of tokens | Scores for the next token |

### Many requests with tokens

An `Engine` runs any number of requests with one model. `model.engine()` has the one that
a `Model` uses.

```rust,no_run
use llm::{Decoder, Engine, Request};

fn main() -> llm::Result<()> {
    let engine = Engine::start(Decoder::open("qwen3:0.6b")?)?;

    let prompt = [785, 6722, 315, 9625, 374]; // "The capital of France is"
    let request = Request::new(prompt).max_tokens(20).temperature(0.6).top_p(0.95);
    for token in engine.generate(request)? {
        println!("{}", token?); // as soon as it is there
    }
    Ok(())
}
```

### One step at a time

`Decoder` is the model without the engine. You decide what each step does, and get
the scores of all tokens. This always takes the most likely one:

```rust,no_run
use llm::{Decoder, nn};
use nn::{Pages, Sequence, Tensor, argmax, embedding};

fn main() -> llm::Result<()> {
    let model = Decoder::open("qwen3:0.6b")?;
    let device = model.device();
    let cache = model.cache(256, 1)?; // room for 256 tokens of one sequence

    let mut new = vec![785, 6722, 315, 9625, 374]; // "The capital of France is"
    let mut cached = 0;
    for _ in 0..20 {
        // One sequence that uses the whole cache, as a single page
        let sequence = Sequence { pages: vec![0], cached, new: new.len(), ..Default::default() };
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
in the cache, and sequences that start the same way can share pages. Some models also
keep a state of fixed size for each sequence, which cannot be shared.

## Models

| Model | `model_type` |
|---|---|
| AFM 4.5B from Arcee | `arcee` |
| Aion 1.0 | `aion_instruct` |
| AliceAI, with experts | `alice_ai` |
| Apertus 1.5 | `apertus1p5` |
| Apertus | `apertus` |
| Bienenelfe Mini, also in FP8 | `bienenelfe1` |
| Bienenelfe 1, in FP8 | `kolibri1` |
| Bienenelfe 1.1, in FP8 | `kolibri1_1` |
| BitNet, with weights of -1, 0 and 1 | `bitnet` |
| EKA 1, with experts | `eka_v1` |
| ERNIE 4.5, with experts | `ernie4_5_moe` |
| EXAONE 4.5, also in FP8 | `exaone4_5` |
| GigaChat 4, with experts, also in FP8 | `gigachat4` |
| GLM 4.7 Flash, with experts | `glm4_moe_lite` |
| HRM-Text | `hrm_text` |
| Inkling 2 Mini | `inkling2_loop` |
| Laguna, with experts, also in FP8 | `laguna` |
| Muse Glimmer 1 and 1.5 | `muse_glimmer` |
| Nemotron Flash | `nemotron_flash` |
| Nemotron Labs Dory 2 | `dory2` |
| Cohere's North Mini Code, with experts, also in FP8 | `cohere2_moe` |
| Olala, with experts | `olala` |
| Phi-4-mini-flash | `phi4flash` |
| Raon 1 Mini | `raon1_mini` |
| Raon 1 nano | `raon1_nano` |
| Sage NCP | `sage_ncp` |
| Sarvam, with experts, also in FP8 | `sarvam_moe` |
| Seed-OSS | `seed_oss` |
| Cohere's Tiny Aya | `cohere2` |
| DeepSeek V3 and R1 in FP8, and small models like GigaChat 3.1 and Moonlight | `deepseek_v3` |
| ERNIE 4.5, without experts | `ernie4_5` |
| EXAONE 4.0, also in FP8 | `exaone4` |
| EXAONE Deep | `exaone` |
| Falcon H1 | `falcon_h1` |
| FlexOlmo | `flex_olmo` |
| Flint, with experts | `flint` |
| Gemma 3 | `gemma3` |
| Gemma 3n | `gemma3n` |
| Gemma 4 12B | `gemma4_unified` |
| Gemma 4, with and without experts | `gemma4` |
| GLM-4 from 2025 | `glm4` |
| gpt-oss, with weights in MXFP4 | `gpt_oss` |
| Granite 3.2 to 4.2, also in FP8 | `granite` |
| Granite 4.0, with and without Mamba-2 layers and experts, also in FP8 | `granitemoehybrid` |
| Granite Swash | `granite_swa` |
| The same with experts | `granitemoe_swa` |
| Gravity, with experts | `gravity_moe` |
| Hunyuan, without experts, also in FP8 | `hunyuan_v1_dense` |
| The same with experts | `hunyuan_v1_moe` |
| HyperCLOVA X Think | `hyperclovax` |
| InternLM3 | `internlm3` |
| Jamba 2 and Jamba Reasoning, with and without experts, also in FP8 | `jamba` |
| JoyAI Flash, with experts, also in FP8 | `joyai_llm_flash` |
| K2 Horizon, also in FP8 | `k2_horizon` |
| Kanana 1.5 with experts | `mixtral` |
| Kanana 2 1.3B | `kanana2_tiny` |
| Kimi Linear, with experts | `kimi_linear` |
| LFM2 and LFM2.5 | `lfm2` |
| The same with experts, also in FP8 | `lfm2_moe` |
| LFM3 | `lfm3` |
| Ling 3 with linear attention and experts, also in FP8 | `bailing_hybrid` |
| Ling, with experts | `bailing_moe` |
| Llama 3, and others with the same layout, among them Falcon-E | `llama` |
| Mellum 2.1 | `mellum` |
| MiMo 7B | `mimo` |
| MiniCPM-SALA | `minicpm_sala` |
| MiniCPM4 and 4.1 | `minicpm` |
| MiniCPM5 with experts | `minicpm5_moe` |
| Ministral 3 and Devstral 2, also in FP8 | `ministral3` |
| Mistral Small 3 and Magistral Small | `mistral` |
| Motif 2.6B and Motif 2 | `Motif` |
| Nanbeige 4.2 and 4.3, also in FP8 | `nanbeige` |
| Nemotron 3 and Nemotron Nano 2, also in FP8 | `nemotron_h` |
| Nemotron Puzzle, also in FP8 | `nemotron_h_puzzle` |
| Nemotron Labs Dory | `dory` |
| NemoChonk, with experts in MXFP4 | `mistral_large5` |
| OLMicro | `olmicro` |
| OLMo 2 | `olmo2` |
| Olmo 3 | `olmo3` |
| Olmo Hybrid | `olmo_hybrid` |
| OLMoE | `olmoe` |
| openPangu Embedded | `PanguEmbedded` |
| openPangu R, with experts | `PanguProMoE` |
| Param 1 | `parambharatgen` |
| Param 2, with experts | `param2moe` |
| Phi-4-mini and Phi-4-reasoning | `phi3` |
| Phi-tiny-MoE and Phi-mini-MoE | `phimoe` |
| PLaMo 2 and 2.1 | `plamo2` |
| PLaMo 3 | `plamo3` |
| Qwen3 with experts, also in FP8 | `qwen3_moe` |
| Qwen3, also in FP8 | `qwen3` |
| Qwen4, with experts, also in FP8 | `qwen4_moe` |
| Qwen3-Next and Qwen3-Coder-Next, also in FP8 | `qwen3_next` |
| Qwen3.5, Qwen3.6 and Qwen3.8, also in FP8 | `qwen3_5` |
| The same with experts | `qwen3_5_moe` |
| QwQ, and Qwen2.5 before it | `qwen2` |
| Ring Mini with linear attention and experts | `bailing_moe_linear` |
| SmolLM3 | `smollm3` |
| Spark X2.5 and X2.6, also in FP8 | `spark2_5` |
| Trinity Nano | `afmoe` |
| Tri 70B | `trillion` |
| Xing 4.0, with experts, also in FP8 | `xing4_0` |
| Youtu-LLM | `youtu` |
| ZAYA1 | `zaya` |

[The list](docs/publishers/README.md) has the names of all models and versions, and says which
ones were compared with Transformers.

### Which models are added

`llm` focuses on a small number of current models, and tests each of them well. A model
can be added if it is:

- **From 2025 or later.** The release date of the model counts, not the age of its layout.
- **An original,** released by the company or lab that made it.

[The list of publishers](docs/publishers/README.md) has hundreds of such models, and says for
each one whether `llm` can run it. Those marked as compared have a name that opens.

If a model has a setting or a weight that `llm` does not know, it does not open,
and the error says why. Running a model slightly wrong is worse than not running
it.

## Speed

Seconds until all requests are done. Lower is better. On an NVIDIA L40S, measured before the
kernels were changed for the numbers further below:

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

On an NVIDIA A40:

| Model | Requests × prompt tokens | `llm` | vLLM | llama.cpp |
|---|---|---|---|---|
| Qwen3-8B | 1 × 128, writes 256 | 6.95 | 7.47 | 7.23 |
| | 64 × 128, writes 256 | 11.1 | 10.9 | 22.1 |
| | 256 × 512, writes 128 | 29.9 | 30.4 | 40.2 |
| | 32 × 2048, writes 1 | 9.67 | 9.36 | 12.4 |
| Qwen3-8B, FP8 | 1 × 128, writes 256 | 4.10 | 4.13 | 4.00 |
| | 64 × 128, writes 256 | 9.22 | 7.85 | 20.0 |
| | 256 × 512, writes 128 | 32.7 | 39.0 | 40.0 |
| | 32 × 2048, writes 1 | 9.97 | 12.8 | 12.1 |
| gpt-oss-20b | 1 × 128, writes 256 | 2.17 | 2.15 | 2.31 |
| | 64 × 128, writes 256 | 8.77 | 7.06 | 11.4 |
| | 256 × 512, writes 128 | 19.4 | 15.9 | 29.4 |
| | 32 × 2048, writes 1 | 5.89 | 5.53 | 8.90 |
| Qwen3.5-4B | 1 × 128, writes 256 | 4.03 | 4.38 | 4.17 |
| | 64 × 128, writes 256 | 7.57 | 8.75 | 10.8 |
| | 256 × 512, writes 128 | 20.2 | 22.0 | 29.0 |
| | 32 × 2048, writes 1 | 6.61 | 5.53 | 7.26 |
| Qwen3.5-35B-A3B, FP8 | 1 × 128, writes 256 | 2.46 | 2.34 | 2.37 |
| | 64 × 128, writes 256 | 11.9 | 16.4 | 16.3 |
| | 256 × 512, writes 128 | 34.6 | 43.6 | |
| | 32 × 2048, writes 1 | 7.56 | 6.42 | 9.98 |

- **Same work for all:** prompts of the same lengths, always the most likely token,
  `BF16`, and no prompt that starts like another. gpt-oss-20b keeps its 4-bit
  weights.
- **FP8 models** in llama.cpp have `Q8_0` weights, which also have 8 bits.
- **Qwen3.5-35B-A3B** gave no result with 256 requests at once in llama.cpp. vLLM ran up to
  224 at once.
- **Versions:** vLLM 0.36.0, and llama.cpp with its `llama-batched-bench` and GGUF files
  from Unsloth. Its commit is `2bbde6c` for the first three models on the A40, and `4ce0974`
  for the others.
- **Where `llm` is still slower:** many requests with gpt-oss, reading prompts with Qwen3.5,
  and 64 requests with Qwen3-8B in FP8.
- **Starting** is not included. It takes 1 to 16 seconds here.
- **Text** instead of tokens takes no extra time that we could measure.

[`speed`](examples/speed.rs) measures this on your own GPU.

## Test

```sh
cargo test                                 # CPU
cargo test --release --features cuda,fetch # also on a GPU
```

The tests compare tiny models with Transformers and need no downloads.
[`compare`](examples/compare.rs) does the same with a published model, and
[`templates.py`](tests/templates.py) with the chat templates of many models.

To try a model in the terminal, run the example [`chat`](examples/chat.rs) with a model
folder.

## License

[MIT](./LICENSE)
