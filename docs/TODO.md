# TODO

What is left to do. [Publishers](publishers/README.md) says for each model whether `llm` can run
it: on 2027-01-02, 234 were compared with the original code, 25 have code but were not compared, and
99 have no code yet or are refused.

## Start here

**Nearly everything that fits on one GPU with up to 96 GB** is done. On 2027-01-02, these gave the
right scores:

- **A100 with 80 GB:** Jamba 2 Mini, Flint 1 and 1.1, JoyAI Flash, Kimi Linear, Qwen4 35B,
  NemoChonk Nano and gpt-oss 120B
- **RTX PRO 6000 with 96 GB:** Qwen3-Next 80B, Qwen3-Coder-Next, Apertus 70B, Hunyuan A13B,
  Bienenelfe 1 and 1.1, Nemotron Labs 3 Puzzle, ZAYA1 74B, openPangu R 72B, AliceAI 80B and
  Tri 70B

What they left open:

- [ ] Qwen4 describes our test pictures well, but its scores with pictures were not compared.
      NemoChonk, Gemma 3n, Apertus 1.5, Inkling 2 Mini and Muse Glimmer also read pictures, and have
      no code for it.
- [ ] Jamba Mini 1.7 should work like Jamba 2 Mini, but without a login there are only GGUF files.
- [ ] Several answers at once with experts: on that A100, Qwen4 wrote 59 tokens/s for one chat, and
      about 110 for 8 together. With gpt-oss 120B, it was 114 and about 210.

Choosing keys is fast enough: with 30,000 tokens in the chat, Qwen4 still wrote 51 tokens/s.

### Not possible on an A40

- **Too large:** TeleChat 2.5 35B and TeleChat 3 36B only come in `BF16` and have no code.
  HyperCLOVA X Think 32B is refused because of its settings for pictures. K2 MoVA 36B was compared
  with 22 layers, because all of them need more than 46 GB.
- **Need a login,** and nobody has an open copy: VaultGemma 1B, PLaMo 3 31B and PLaMo 2.1 8B.
- **Only GGUF files without a login:** Jamba Mini 1.7, Param 1 5B, PLaMo 2 8B and PLaMo 3 2B. No open
  page has their `config.json`, so `llm` would have to read the settings from the GGUF file.
- **Open copies since 2027-01-02,** not compared yet: Gemma 3 27B and Tri 21B.
- **Not clear:** the settings of openPangu Embedded 7B say 16,000,000 for its positions, and its
  weights file 1,000,000. Both predict 41,000 tokens equally well.

## After that: larger models

1. **13 large originals** in `BF16` on a GPU with 80 GB: LFM2.5 24B, Qwen3.5 27B and 35B, Qwen3.6 27B
   and 35B, Qwen3.8 27B, Qwen3 30B and 32B, Qwen3-Coder 30B, Granite 4.1 and 4.2 30B, Granite 4.0 H
   Small and Nemotron 3 Nano 30B. Their smaller versions work. They are about 790 GB to download.
2. **Models with code that need more than 48 GB,** on a GPU with about 140 GB: Qwen3.5-122B,
   and the larger ones of types that work.
3. **`qwen4_exp`,** which is close to `qwen4_moe`. Of that, the table for groups of tokens stays in
   the files, so Qwen4-35B-A3B in FP8 might even fit into 48 GB.
4. **`deepseek_v32` and `deepseek_v4`.** Too large for one GPU, so only the first layers can be
   compared. Their index picks the keys as in Qwen4 (`src/layers/chosen.rs`). GigaChat 4 could use the
   same to read more than 2,048 tokens.
5. **Mistral Small 4** (`mistral4`), and NVIDIA's NVFP4 weights with 4 bits.
6. **Models that are only refused** [because of a setting](publishers/README.md#refused-because-of-a-setting),
   such as the larger Ling models.

## New features

**Shared beginnings are the next one.** An agent sends the whole chat again after each call, and all
of it is read from the start each time. Requests that start the same way should use the same cache
pages. Models with a state also need a copy of it at the right places, and pictures have to be part of
the comparison.

**Several GPUs** take turns today: while one works, the others wait. Two steps are left:

- [ ] Keep all of them busy when there are many requests, with one group of requests for each GPU.
- [ ] Split each layer over the GPUs, so that a single answer is faster. This needs `all_reduce` and
      `all_gather` in `nn`.

Later, in no fixed order: video, sound, and guessing several tokens at once.

## Smaller things

Speed and memory:

- [ ] A smaller cache for DeepSeek's attention. GigaChat 3.1 keeps 12,288 values for each position
      and layer, and the compressed form has 576. `attention` in `nn` has to be fast with it.
- [ ] Faster prompts with gated delta layers (Qwen3.5). Each token waits for the one before it.
- [ ] Fewer GPU calls for one request at a time. Qwen3.5-35B-A3B needs about 1,500 for each token.
- [ ] gpt-oss-20b takes about 20% longer than in vLLM, except for prompts.
- [ ] Faster random sampling. With 64 requests, Qwen3-0.6B writes 7,300 tokens per second without it,
      6,200 with `top_k` and 4,400 with only `top_p`, which sorts the whole vocabulary.
- [ ] Less memory for GGUF files in 4 bits. Parts of them have 5 or 6 bits, which take 8 on the GPU.
- [ ] Faster loading, with several files read at once.

Everything else:

- [ ] In `BF16`, the fast kernels sometimes round worse than the portable ones. It is not known yet
      which operation causes most of it. On an RTX PRO 4500, the tiny `glm4_moe_lite` is 0.21 away, and
      `gives_the_same_scores_as_transformers` allows 0.2. In `F32`, it is exact.
- [ ] Strict tools with Nanbeige 4 and 4.1. Their `tokenizer.json` splits `<tool_call>` into several
      tokens, and Transformers 5 does not. Calls without `strict` work.
- [ ] GGUF files of Raon 1 and GigaChat 4, which pack their weights in ways of their own.
- [ ] More of JSON Schema, such as `uniqueItems` and `propertyNames`. In JSONSchemaBench, 6,750 of
      11,306 schemas work.
- [ ] `min_p` in `ollm`. `llm` has it.

## What belongs in llm

| Not in `llm` | Where |
|---|---|
| GPU code and operations that any model could use | `nn` |
| File formats | `safetensors`, `gguf` |
| Turning text into tokens | `tokenizer` |
| Downloads | `hf` |
| HTTP and the command line | `ollm` |

## Adding a model

1. **Check that it is an original.** The company or lab that trained it has to have released it
   itself, in 2025 or later.
2. **Check that it needs code.** If its `model_type` is already in `src/models/`, it does not.
3. **Add a folder** in `src/models/`, named after `model_type`, and its `MODEL` to the list in
   `src/models/mod.rs`. If the model also takes pictures or sound, use the `model_type` of its text
   part, without `_text`.
   - `config.rs` reads its `config.json`. Every setting is used, checked or ignored on purpose.
   - `mod.rs` builds the layers, names their weights, and says how the model separates its reasoning
     from the answer. If it does that in its own way, this is in `chat.rs`.
   - Other files are for layers that only this model has. A layer moves to `src/layers/` when a second
     model needs it.
4. **Add a tiny version** to `tests/reference.py`, or to `tests/others.py` if Transformers does not
   have the model, and to `tests/decoder.rs`.
5. **Compare the published model** on a GPU:

   ```bash
   python tests/reference.py real FOLDER TEXT reference.data
   cargo run --release --features cuda,fetch --example compare FOLDER reference.data
   ```

   It uses all GPUs, so that two can hold a model in `F32` that is too large for one.

   `layers` in place of `real` is for models larger than the memory. In `F32`, all best tokens should
   be the same. Then add its address to `compared` in its `mod.rs`.
6. **If it reads pictures,** add a `vision.rs` with its encoder, and a tiny version to
   `tests/pictures.py`.
7. **Check what it can do.** `cargo test the_list_says` compares the list with the templates. If the
   model calls tools in a new way, its form goes into `src/chat/calls/`.
8. **Update [publishers](publishers/README.md).** `python3 docs/publishers/facts.py ORG/MODEL` prints
   an entry. `UPDATE_DOCS=1 cargo test --test publishers` writes the tables, and
   `python3 scripts/models.py` the names that `Model::open` knows. Then add it to the README.

**On the GPU machine:** read the `config.json` of a model before downloading it. Download the next one
while the last one is compared. In `F32`, a model without FP8 weights needs 4 bytes for each parameter,
so 48 GB are enough for about 10 billion. Set `HF_HUB_OFFLINE=1` and `USE_HUB_KERNELS=0` for
`reference.py`.
