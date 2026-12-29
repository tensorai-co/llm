# TODO

What `llm` can do today, and what comes next. Each step ends with something that
runs and is checked.

## Start here

Where work stopped on 2026-12-28, in the order to go on.

1. **Find out why Qwen3.5-35B-A3B-FP8 differs.** In `F32` it gives the same best token
   for 1,300 of 1,310 positions, with an average error of 0.119. Qwen3.6-35B-A3B-FP8 has
   the same settings and matches exactly, so the difference is probably in the files or in
   how the reference reads them. Compare the names, types and shapes of the weights in the
   two first, which needs only the start of each file. Then compare layer by layer.
   Version `9d1823d`.
2. **Compare the rest of what fits into 48 GB:** Qwen3-Coder-30B-A3B-Instruct-FP8,
   Qwen3-32B-FP8 and Qwen3.5-27B-FP8.
3. **Compare the first 8 layers of Qwen3-Next-80B-A3B-FP8 and QwQ-32B.** Copy the weights
   of these layers into a smaller model, and set `num_hidden_layers` to 8. The whole models
   need a GPU with 96 GB, and so does Qwen3-Coder-Next.
4. **Measure Qwen3-30B-A3B-FP8 again in `BF16`.** Its numbers in [MODELS.md](MODELS.md)
   come from before a fix in `nn`: 8-bit experts could be used before they had arrived in
   the GPU's fast memory. 4-bit weights, as in gpt-oss, were not affected.
5. **Measure speed** for one Qwen3.5 model without experts and one with, next to vLLM and
   llama.cpp, for the [README](../README.md#speed). Install vLLM before any downloads, in
   its own environment. It needs more than 10 GB of disk.
6. **Try [`chat`](../examples/chat.rs)** with a Qwen3.5 model. So far only scores and
   tokens were compared, not whole answers.
7. **Qwen4** (`qwen4_moe` and `qwen4_exp`). New parts: sparse attention, where a small
   index picks the keys to look at (`indexer_*`), hyper-connections (`hc_*`), a table for
   short groups of tokens (`ngram_*`, `ple_*`), and `sigmoid` in place of `silu` for the
   gates of linear attention (`output_gate_type`). By the settings, the table has about 20
   of the 57 billion values, and each token needs only a few of its rows. It could stay in
   main memory, and Qwen4-35B-A3B in FP8 might then fit into 48 GB. This is not tested.

After Alibaba come Google and DeepSeek. The largest models, from Qwen3.5-122B on, need
several GPUs.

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
- [ ] **5. All models of one publisher after the other.** Alibaba comes first. The
      code for Qwen3.5 to Qwen3.8, Qwen3-Next and QwQ is there, with linear attention and
      a state of fixed size for each request. [What is left](#start-here) is above.
- [ ] **6. Shared beginnings:** requests that start the same way use the same
      cache pages. Models with a state also need a copy of it at the right places.
- [ ] **7. Agents:** tool calls and answers that follow a schema.

Later, in no fixed order: several GPUs, pictures, guessing several tokens at once
(speculative decoding), and GGUF.

Smaller things:

- [ ] Models with experts are slower than in vLLM and llama.cpp. About half of the
      time goes into the products with the experts' matrices, which is work for
      `nn`. The rest is about 900 small GPU calls for each step of gpt-oss-20b.
      Joining some of them would help.
- [ ] Faster random sampling. With 64 requests at once, Qwen3-0.6B writes 7,300 tokens
      per second when it always takes the most likely one, 6,200 with `top_k` and 4,400
      with only `top_p`, which sorts the whole vocabulary.
- [ ] A few models with a known type are refused because of a setting. See
      [publishers](publishers/README.md#refused-because-of-a-setting).
- [ ] The text part of models that also read pictures works, but a picture cannot be
      given yet.
- [ ] `repetition_penalty` and `min_p`. A model that recommends one of them does not open
      as a `Model` yet.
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
6. **Update [publishers](publishers/README.md),** which says for each model whether `llm`
   can run it. A test checks this, too.
