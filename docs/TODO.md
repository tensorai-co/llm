# TODO

What `llm` can do today, and what comes next. Each step ends with something that
runs and is checked.

## Start here

Where work stopped on 2026-12-31, in the order to go on.

1. **Try 13 large originals** in `bf16` on a GPU with 80 GB: LFM2.5 24B, Qwen3.5 27B and 35B,
   Qwen3.6 27B and 35B, Qwen3.8 27B, Qwen3 30B and 32B, Qwen3-Coder 30B, Granite 4.1 and 4.2 30B,
   Granite 4.0 H Small and Nemotron 3 Nano 30B. Their smaller versions work. They are about 790 GB
   to download.
2. **Compare the models that need more than 48 GB,** in one session on a GPU with about
   140 GB: Qwen3-Next-80B, Qwen3-Coder-Next, QwQ-32B, Qwen3.5-122B, gpt-oss-120b, the
   larger Gemma 4 models, and Mistral Small 3 with Magistral Small. For some of them, the
   first layers [match already](MODELS.md).
3. **Qwen4** (`qwen4_moe` and `qwen4_exp`). Best before the session above, so that it can be
   compared in the same one. New parts: sparse attention, where a small
   index picks the keys to look at (`indexer_*`), hyper-connections (`hc_*`), a table for
   short groups of tokens (`ngram_*`, `ple_*`), and `sigmoid` in place of `silu` for the
   gates of linear attention (`output_gate_type`). By the settings, the table has about 20
   of the 57 billion values, and each token needs only a few of its rows. It could stay in
   main memory, and Qwen4-35B-A3B in FP8 might then fit into 48 GB. This is not tested.
4. **Pictures and sound for models that only read text so far:** Gemma 3, Gemma 3n and Apertus 1.5.
5. **`deepseek_v32` and `deepseek_v4`,** the newer models from DeepSeek. Each is far
   too large for one GPU, so only the first layers can be compared. The attention with
   compressed keys and values is there (`layers::LatentAttention`). New is a small index
   that picks the keys to look at, and Qwen4 has one, too.
6. **Mistral Small 4** (`mistral4`) and the larger Mistral models, and NVIDIA's NVFP4 weights with
   4 bits.
7. **The last small models.** Each needs parts that no other model has: Phi-4-mini-flash
   (`phi4flash`), Nemotron Flash (`nemotron_flash`), Nemotron Labs Dory 2 (`dory2`), Sage
   (`sage_ncp`), Raon 1 Nano (`raon1_nano`) and VaultGemma (`vaultgemma`). Param 1 5B and 7B and
   the 2B and 8B models of PLaMo need a login, and nobody has an open copy.
   openPangu Embedded 7B has two different settings for its positions: its settings say 16,000,000 and
   its weights file 1,000,000. Both predict 41,000 tokens equally well, so it is not known which one is right.
8. **Larger models of types that work:** EXAONE 4.0 32B, GLM-4 32B, Apertus 70B, Trinity Mini 26B,
   Trinity Large and the larger Ling 1.5 and 2.0 models. They should run, but nobody has tried it.

**Tips for the GPU machine:** check the settings of a model with its `config.json` before
downloading it. Download the next model while the last one is compared, and keep the files
if something fails. In `F32`, a model without FP8 weights needs 4 bytes for each
parameter, so 48 GB are enough for about 10 billion. Set `HF_HUB_OFFLINE=1` and
`USE_HUB_KERNELS=0` for `reference.py`.

## Steps

- [x] **1. One model:** `Decoder` runs Qwen3 and gives the same scores as
      Transformers.
- [x] **2. More models:** Llama, Qwen3 with experts in FP8, and gpt-oss in MXFP4.
- [x] **3. Many requests:** `Engine` hands out cache pages, adds and removes
      requests between steps, and chooses tokens. [The README](../README.md#speed)
      compares its speed with vLLM and llama.cpp.
- [x] **4. Text:** `Model` chats, with chat templates, streaming, stop words and separate
      reasoning. [MODELS.md](MODELS.md#chat-templates) says how it was compared.
- [ ] **5. All models of one publisher after the other.** The
      code for Alibaba (without Qwen4), IBM, Google's Gemma 4, TII, Liquid AI, DeepSeek V3
      and R1, and most of Mistral, NVIDIA and Ai2 is there.
      [What is left](#start-here) is above.
- [ ] **6. Shared beginnings:** requests that start the same way use the same
      cache pages. Models with a state also need a copy of it at the right places.
- [x] **7. Agents:** tool calls and answers that follow a schema.
- [x] **8. Pictures** for Qwen3.5 and later, Ministral 3, Devstral 2 and Gemma 4.
      [MODELS.md](MODELS.md#pictures) says how they were compared.

**Shared beginnings are the next step.** An agent sends the whole chat again after each call, and
all of it is read from the start each time. With pictures, the picture has to be part of the
comparison.

Later, in no fixed order: several GPUs, video, sound (only Gemma 4 has it in the list), guessing
several tokens at once (speculative decoding).

Smaller things:

- [ ] A smaller cache for DeepSeek's attention. It has a key and a value for each head,
      which are 12,288 values for each position and layer of GigaChat 3.1. The compressed
      form has 576. For that, `attention` in `nn` has to be fast with heads of this size.
- [ ] Reading prompts with gated delta layers (Qwen3.5) is slower than in vLLM. Each token
      waits for the one before it. Working on blocks of tokens is a task for `nn`.
- [ ] Fewer GPU calls for one request at a time. Normalizing, turning and storing keys, and
      choosing the experts, are still separate calls. Each takes 2 to 3 µs, and
      Qwen3.5-35B-A3B needs about 1,500 of them for each token.
- [ ] gpt-oss-20b takes about 20% longer than in vLLM, except for prompts. Most of the time
      goes into the products with the experts' matrices.
- [ ] In `BF16`, the fast kernels sometimes round worse than the portable ones, and so does
      Transformers. [MODELS.md](MODELS.md) has numbers for Gemma 4 E2B and LFM2.5-8B-A1B.
      The operation that causes most of it is not known yet.
- [ ] Faster random sampling. With 64 requests at once, Qwen3-0.6B writes 7,300 tokens
      per second when it always takes the most likely one, 6,200 with `top_k` and 4,400
      with only `top_p`, which sorts the whole vocabulary.
- [ ] A few models with a known type are refused because of a setting. See
      [publishers](publishers/README.md#refused-because-of-a-setting).
- [ ] Pictures for `gemma4:12b`. It has no part of its own for them, and reads them with an
      attention that looks in both directions.
- [ ] Reasoning for Granite 3.2 and 3.3, Apertus 8B, MiMo 7B and MiniCPM4.1. They have no tokens of
      their own for it, and write it as ordinary text, so it is part of the answer for now.
- [ ] More of JSON Schema, such as `uniqueItems`, `propertyNames` and more formats. A schema with
      something unknown is an error. In JSONSchemaBench, 6,750 of 11,306 schemas work.
- [ ] Less memory for GGUF files in 4 bits. Parts of them have 5 or 6 bits, which take 8 on
      the GPU, so a model needs up to 1.4 times the size of its file. For that, `nn` needs codes
      with 6 bits.
- [ ] `min_p`. A model that recommends it does not open as a `Model` yet.
- [ ] Faster loading, with several files read at once

## What belongs in llm

| Not in `llm` | Where |
|---|---|
| GPU code and operations that any model could use | `nn` |
| File formats | `safetensors`, `gguf` |
| Turning text into tokens | `tokenizer` |
| Downloads | `hf` |
| HTTP and the command line | `ollm` |

## Adding a model

1. **Check that it is an original.** The company or lab that trained it has to
   have released it itself, in 2025 or later. The model card says whether it was built
   from another model.
2. **Check that it needs code.** If its `model_type` is already in `src/models/`,
   it does not.
3. **Add a folder** in `src/models/`, named after `model_type`, and its `MODEL` to the
   list in `src/models/mod.rs`. If the model also takes pictures or sound, use the
   `model_type` of its text part, without `_text`.
   - `config.rs` reads its `config.json`. Every setting is either used, checked or
     ignored on purpose.
   - `mod.rs` builds the layers and names their weights. It also says how the model
     separates its reasoning from the answer. If it does that in its own way, this is in
     `chat.rs`.
   - Other files are for layers that only this model has. A layer moves to
     `src/layers/` when a second model needs it.
4. **Add a tiny version** to `tests/reference.py` and `tests/decoder.rs`.
5. **Compare the published model** on a GPU with the `compare` example. Add its
   address to `MODEL` in its `mod.rs`, and the result and the exact version to
   [MODELS.md](MODELS.md). A test checks that both name the same models.
6. **If it reads pictures,** add a `vision.rs` with its encoder, and a tiny version to
   `tests/pictures.py`, which also writes what Transformers sees in a published model.
7. **Check what it can do.** `cargo test the_list_says` compares the list with the templates. If the
   model calls tools in a new way, its form goes into `src/chat/calls/`.
8. **Update [publishers](publishers/README.md),** which says for each model whether `llm`
   can run it. A test checks this, too. Then `python scripts/models.py` writes the list of names
   that `Model::open` knows.
