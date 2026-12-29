# TODO

What `llm` can do today, and what comes next. Each step ends with something that
runs and is checked.

- [x] **1. One model:** `Decoder` runs Qwen3 and gives the same scores as
      Transformers.
- [x] **2. More models:** Llama, Qwen3 with experts in FP8, and gpt-oss in MXFP4.
- [x] **3. Many requests:** `Engine` hands out cache pages, adds and removes
      requests between steps, and chooses tokens. [The README](../README.md#speed)
      compares its speed with vLLM and llama.cpp.
- [x] **4. Text:** `Model` chats, with chat templates, streaming, stop words and separate
      reasoning. [MODELS.md](MODELS.md#chat-templates) says how it was compared.
- [ ] **5. Shared beginnings:** requests that start the same way use the same
      cache pages.
- [ ] **6. Agents:** tool calls and answers that follow a schema.

Later, in no fixed order: several GPUs, models with a state of fixed size,
guessing several tokens at once (speculative decoding), and GGUF.

Smaller things:

- [ ] Models with experts are slower than in vLLM and llama.cpp. About half of the
      time goes into the products with the experts' matrices, which is work for
      `nn`. The rest is about 900 small GPU calls for each step of gpt-oss-20b.
      Joining some of them would help.
- [ ] Faster random sampling. With 64 requests at once, Qwen3-0.6B writes 7,300 tokens
      per second when it always takes the most likely one, 6,200 with `top_k` and 4,400
      with only `top_p`, which sorts the whole vocabulary.
- [ ] Nine models with a known type are refused because of a setting. Some of these have no
      effect here, such as `resid_pdrop`, which is only for training. See
      [publishers](publishers/README.md#refused-because-of-a-setting).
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
