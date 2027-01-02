# Publishers and their models

Which open models there are, and whether `llm` can run them. There is one file for each
publisher, the company or lab that trained the models.

The lists try to be complete. A model is in them if it

- appeared in **2025 or later,**
- is an **original** from the publisher, not a changed model of somebody else, and
- writes **text,** one token after the other. It may also read pictures or sound.

There is **one entry for each model and size.** Later updates with only a new date are the
same model. Smaller copies are its versions. Not in the lists are models for one special
purpose, such as medicine or safety, and small experiments.

**Instruct models come first.** Most models are released in two forms:

- A **base** model, also called pretrained, only continues a text.
- An **instruct** model was trained further to follow instructions and to chat. Names also say
  `it` or `chat`.

The list has the instruct model. A base model is there only if its publisher has no instruct
model of it. Instruct models that somebody else made from it are other models.

The lists are a map, not a promise. Only the models marked as `compared` were checked.

## What the files say

```yaml
  - name: qwen3:8b               # our name
    added: 2025-04-27            # when its page appeared on Hugging Face
    type: qwen3                  # the name of its folder in src/models
    parameters: 8.19B            # in the files, with parts for pictures and sound
    context: 40960               # the most tokens, as in config.json
    capabilities: [tools, reasoning]
    support: compared
    versions:                    # the original first, each with an exact commit
      bf16: https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218
      fp8: https://huggingface.co/Qwen/Qwen3-8B-FP8/tree/220b46e3b2180893580a4454f21f22d3ebb187d3
      q4_k_m: https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf
```

| Support | Meaning |
|---|---|
| `compared` | At least one version gives the same results as Transformers |
| `untested` | `llm` knows its type and all of its settings, but nobody has compared it |
| `planned` | Does not open yet |

Each comparison runs about 2,000 tokens in `F32`, where the scores differ by less than 0.0001 or so.
**Some models were too large for that** on a card with 48, 80 or 96 GB:

- Models that only come in `BF16` or `F32`, with 21 to 81 billion parameters, were first rounded to
  FP8, for both sides in the same way. So the code is checked, but not each original weight.
- K2 Horizon, K2 Horizon MoVA, Villanova 2 and EXAONE 4.5 were compared with about half of their
  layers, and Gemma 4 26B with 6 of 30. For Gemma 4 12B and Mistral Small 3.2, this is only true for
  the comparison with pictures.
- gpt-oss 120B was compared with 3 of its 36 layers, and answered a few questions with all of them.

**NemoChonk was not compared with the original program,** because Mistral's only runs on newer GPUs.
`tests/mistral_large5.py` follows its formulas in PyTorch. Both could share a mistake in reading them,
so we also checked that the model predicts a text well and answers questions.

**openPangu, AliceAI and Tri 70B were compared with our own version in PyTorch,** which follows the
code on their pages (`tests/others.py`). Both could share a mistake in reading it, so we also checked
that they predict a text well and answer.

**Bienenelfe 1.1 cannot be compared exactly.** It rounds keys to 4 bits before it chooses which ones
count, so tiny differences grow: the original, with its input changed by 0.00003%, is as far from
itself (0.15 to 0.17 for each score) as `llm` is from it (0.14). It found six of six facts in texts
with 20,000 and 60,000 characters.

**Tri 70B does not really use tools.** Its chat template knows functions, but in 15 of 15 tries it
wrote the call as plain text, without the tags that its template asks for.

**GigaChat 4 reads at most 2,048 tokens in `llm`.** After that, an index chooses which earlier tokens
count, and its code does not do that yet.

`capabilities` are what the publisher's model can do. `tools` means that its chat template knows
functions that the model can ask for, and `reasoning` that it can think before it answers.
`input_modalities` is there if the model reads more than text: `image`, `video` or `audio`. This is
about the model, not about `llm`: `models.json` only lists what works today. For gated models, their
files could not be read, so `capabilities` may be missing.

Some other entries have more: `experts` is their number in each layer, `layers` are the kinds of
layers, `gated` means that Hugging Face asks you to accept terms before a download, and
`unknown_settings` are the reason why `llm` refuses a model although it has code for the
type. `page` is there instead of `versions` if the weights are only in files that can run
code, such as `.bin`. `llm` does not read those. For gated models, it is the original, and
`versions` are [open copies](#gated-models). `incomplete` means the same for an original that has no
chat template or tokenizer file for other libraries, such as Mistral Small 3.2.

**Facts come from the publisher's own files.** What they don't say is left out: `layers` is
only there if `config.json` lists them. So a model without it can still have unusual layers.

## Names

A model is `name:size`, and one version of it is `name:size@version`, such as
`qwen3:8b@fp8`. The name follows from the official one:

1. Leave out the account, use small letters, and split the rest at each `-`.
2. Drop the words that do not tell models apart:
   - `instruct`, `it`, `chat`, `sft`, `pt` and `nvidia`,
   - dates, such as `2512` or `03-2025`,
   - versions, such as `fp8`,
   - the active size and the number of experts, such as `a3b`, `17b-16e` or `7a1b`.
3. Take out the size. If there are several, it is the one closest to the number of
   parameters. If there is none, it is that number: whole from 10 up, else with one decimal.
4. Join a number to the word before it: `granite-4.2` is `granite4.2`.

| Official | Ours |
|---|---|
| `Qwen/Qwen3.5-35B-A3B` | `qwen3.5:35b` |
| `mistralai/Ministral-3-8B-Instruct-2512` | `ministral3:8b` |
| `google/gemma-4-E2B-it` | `gemma4:e2b` |
| `ibm-granite/granite-4.0-h-small` | `granite4.0-h-small:32b` |

**No two models have the same name.** The tests check that, and that each name follows the rule.

## Versions

A model has at most three, one of each size:

| Size | Version |
|---|---|
| Original | The largest from the publisher. Mostly `bf16`, sometimes `f32`, `fp8`, `mxfp4` or another one |
| 8 bits | `fp8` from the publisher, else `q8_0` |
| 4 bits | `q4_0` if the publisher trained the model for it, else `q4_k_m` |

An original with 8 or 4 bits is also the version of that size. `q8_0`, `q4_0` and `q4_k_m` are GGUF
files. They come from the publisher, or from unsloth if the publisher has none. Other formats
are left out, because they repeat one of these sizes.

### Gated models

Names have to work for everybody, without an account. If the publisher's page needs a login, its
versions come from an open copy: from unsloth, or else from the account that most people use.

- A copy of the original has **exactly the same weights**. Hugging Face shows the checksum of each
  file, also for gated pages, so anybody can compare them.
- Tri 21B is an exception: somebody rounded it from `F32` to `F16`, which nobody can check without a
  login.
- If nobody has such a copy, the GGUF files are enough. `settings` is then a page with the
  settings and with the same tokenizer as the original.
- Without either, the model stays `planned`.

## Add a model

```sh
python docs/publishers/facts.py Qwen/Qwen3-8B    # prints its entry
UPDATE_DOCS=1 cargo test --test publishers        # checks the files, writes the overview
```

<!-- written by tests/publishers.rs -->

**358 models from 63 publishers, in 741 versions:** 234 models compared, 25 untested, 99 planned.

## With code

The versions in bold were compared. The others were only checked with a short question, or not at all.

| Model | Versions | Type | Support |
|---|---|---|---|
| `olmicro-base:810m` | **[`bf16`](https://huggingface.co/allenai/olmicro-810m-base/tree/20b0f7e2f60945e1c301a59587f093e934395854)** | `olmicro` | compared |
| `olmicro-base:450m` | **[`bf16`](https://huggingface.co/allenai/olmicro-450m-base/tree/24b0186980af347b9bad0ffc5b43363fef50892b)** | `olmicro` | compared |
| `olmicro-base:275m` | **[`bf16`](https://huggingface.co/allenai/olmicro-275m-base/tree/04437a6ce781aa9fbd3063f74d372cf7e1999c06)** | `olmicro` | compared |
| `olmicro-base:2.7b` | **[`bf16`](https://huggingface.co/allenai/olmicro-2.7b-base/tree/7a7826f1f95306b8e8f11da69a4ae6905dceab89)** | `olmicro` | compared |
| `olmicro-base:1.4b` | **[`bf16`](https://huggingface.co/allenai/olmicro-1.4b-base/tree/fa0993b51e6b1d0152332f4988edb7ddf9c66aeb)** | `olmicro` | compared |
| `olmo-hybrid:7b` | **[`bf16`](https://huggingface.co/allenai/Olmo-Hybrid-Instruct-SFT-7B/tree/15ec262d91de5a2729e445a1c190c17573239a8a)** | `olmo_hybrid` | compared |
| `olmo3.1:32b` | **[`bf16`](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct/tree/ac0587e4a7744a551c059d8cd17ba220bc940dae)**, [`q8_0`](https://huggingface.co/unsloth/Olmo-3.1-32B-Instruct-GGUF/blob/8560671d3678feb9071a684b7110b2df87b49473/Olmo-3.1-32B-Instruct-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Olmo-3.1-32B-Instruct-GGUF/blob/8560671d3678feb9071a684b7110b2df87b49473/Olmo-3.1-32B-Instruct-Q4_K_M.gguf) (unsloth) | `olmo3` | compared |
| `olmo3:7b` | **[`bf16`](https://huggingface.co/allenai/Olmo-3-7B-Instruct/tree/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc)**, [`q8_0`](https://huggingface.co/unsloth/Olmo-3-7B-Instruct-GGUF/blob/a2a9ae53f5a95087616b3f45ca96e9d2631344ee/Olmo-3-7B-Instruct-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Olmo-3-7B-Instruct-GGUF/blob/a2a9ae53f5a95087616b3f45ca96e9d2631344ee/Olmo-3-7B-Instruct-Q4_K_M.gguf) (unsloth) | `olmo3` | compared |
| `flexolmo:7x7b` | **[`f32`](https://huggingface.co/allenai/FlexOlmo-7x7B-1T/tree/0dabfa2e5fd7d8c4bec7e3d3b1a05608255fb096)** | `flex_olmo` | compared |
| `olmo2:1b` | **[`bf16`](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct/tree/48d788eca847d4d7548f375ad03d3c9312f6139e)**, [`q8_0`](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct-GGUF/blob/62f8c199538474c3e33ed5d7e0580abd66686a27/OLMo-2-0425-1B-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct-GGUF/blob/62f8c199538474c3e33ed5d7e0580abd66686a27/OLMo-2-0425-1B-Instruct-Q4_K_M.gguf) | `olmo2` | compared |
| `olmo2:32b` | **[`bf16`](https://huggingface.co/allenai/OLMo-2-0325-32B-Instruct/tree/6be039a1d9a088cf7f1b835cf1f570d0eac956f8)**, [`q8_0`](https://huggingface.co/allenai/OLMo-2-0325-32B-Instruct-GGUF/blob/66b39389b9c7839798fb4c9b85c849f194ad8c67/OLMo-2-0325-32B-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/unsloth/OLMo-2-0325-32B-Instruct-GGUF/blob/c10a156f8a43b8f175c306dc5e341281eb2f7cf0/OLMo-2-0325-32B-Instruct-Q4_K_M.gguf) (unsloth) | `olmo2` | compared |
| `olmoe:7b` | **[`bf16`](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/tree/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e)**, [`q8_0`](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/blob/2ac1d27317927518c9ef7bd99f91f3f1e4ee288d/OLMoE-1B-7B-0125-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/blob/2ac1d27317927518c9ef7bd99f91f3f1e4ee288d/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf) | `olmoe` | compared |
| `ai21-jamba2-mini:52b` | [`bf16`](https://huggingface.co/ai21labs/AI21-Jamba2-Mini/tree/24cbbd23e3df170f254aa601d907cdf416ffd344), **[`fp8`](https://huggingface.co/ai21labs/AI21-Jamba2-Mini-FP8/tree/df29783883ef31ab1b23aa541919e643834b7a4a)** | `jamba` | compared |
| `ai21-jamba2:3b` | **[`bf16`](https://huggingface.co/ai21labs/AI21-Jamba2-3B/tree/525c6c8e1d9f5bddedfbdc1dbb0ade2df84230c9)** | `jamba` | compared |
| `ai21-jamba-reasoning:3b` | **[`bf16`](https://huggingface.co/ai21labs/AI21-Jamba-Reasoning-3B/tree/7524370414253301341370beba35e3d549cbf5f3)**, [`q4_k_m`](https://huggingface.co/ai21labs/AI21-Jamba-Reasoning-3B-GGUF/blob/462e08a43c3c32f6b8b85f79ff0796e484d7b65a/jamba-reasoning-3b-Q4_K_M.gguf) | `jamba` | compared |
| `bienenelfe-mini:12b` | **[`fp8`](https://huggingface.co/Aleph-Alpha/Bienenelfe-Mini/tree/4c0e8a1dcd3dbdf94ae16ec5eebb3cd19d9fc1d5)**, [`q4_k_m`](https://huggingface.co/Aleph-Alpha/Bienenelfe-Mini-GGUF/blob/0786ea75f40cceaf684456b03259fe507ee6b9cd/Bienenelfe-Mini-Q4_K_M.gguf) | `bienenelfe1` | compared |
| `bienenelfe1.1:75b` | **[`fp8`](https://huggingface.co/Aleph-Alpha/Bienenelfe-1.1/tree/240734afff498ddbb37064bd4f37e98cde4dd2bf)**, [`q4_k_m`](https://huggingface.co/Aleph-Alpha/Bienenelfe-1.1-GGUF/blob/6fbbeacdf30f6e7f85ba8c0d9e2bd64c97e5f297/Bienenelfe-1.1-Q4_K_M.gguf) | `kolibri1_1` | compared |
| `bienenelfe1:78b` | [`bf16`](https://huggingface.co/Aleph-Alpha/Bienenelfe-1-BF16/tree/a8949c6fe0cbe3e9d97b33f525f95e0f2914eca2), **[`fp8`](https://huggingface.co/Aleph-Alpha/Bienenelfe-1/tree/7576af3f70ffc13a1c2e75e7b370ac709c16eb6d)** | `kolibri1` | compared |
| `qwen4:35b` | [`bf16`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8), **[`fp8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)** | `qwen4_moe` | compared |
| `qwen3.8:27b` | [`bf16`](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0), **[`fp8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81)** | `qwen3_5` | compared |
| `qwen3.6:27b` | [`bf16`](https://huggingface.co/Qwen/Qwen3.6-27B/tree/1cda14dd71a3f47115850eb790f416f165da1cb5), **[`fp8`](https://huggingface.co/Qwen/Qwen3.6-27B-FP8/tree/a56219b8202864dc6d3e565be5ff1eea01f54cb4)**, [`q4_k_m`](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/blob/82d411acf4a06cfb8d9b073a5211bf410bfc29bf/Qwen3.6-27B-Q4_K_M.gguf) (unsloth) | `qwen3_5` | compared |
| `qwen3.6:35b` | [`bf16`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7), **[`fp8`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/tree/c653bba46dfa06e9658dcc0b0dc87fe4685f14a2)** | `qwen3_5_moe` | compared |
| `qwen3.5:2b` | **[`bf16`](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)**, [`q8_0`](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf) (unsloth) | `qwen3_5` | compared |
| `qwen3.5:0.8b` | **[`bf16`](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)**, [`q8_0`](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf) (unsloth) | `qwen3_5` | compared |
| `qwen3.5:9b` | **[`bf16`](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)**, [`q8_0`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf) (unsloth) | `qwen3_5` | compared |
| `qwen3.5:4b` | **[`bf16`](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)**, [`q8_0`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf) (unsloth) | `qwen3_5` | compared |
| `qwen3.5:35b` | [`bf16`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/2508b2437e382c605eb0fc52b83f5545960f6b4a), **[`fp8`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8/tree/9d1823d2dee688a6b25e77009dc727688c44936e)**, [`q4_k_m`](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/blob/bc014a17be43adabd7066b7a86075ff935c6a4e2/Qwen3.5-35B-A3B-Q4_K_M.gguf) (unsloth) | `qwen3_5_moe` | compared |
| `qwen3.5:27b` | [`bf16`](https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9), **[`fp8`](https://huggingface.co/Qwen/Qwen3.5-27B-FP8/tree/97f5941bf617e31c5e237364a8602ce3f03a551a)**, [`q4_k_m`](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/blob/3221f178a6b842d04f1fb42f1c413534adcc0a6a/Qwen3.5-27B-Q4_K_M.gguf) (unsloth) | `qwen3_5` | compared |
| `qwen3-coder-next:80b` | [`bf16`](https://huggingface.co/Qwen/Qwen3-Coder-Next/tree/a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb), **[`fp8`](https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8/tree/da6e2ed27304dd39abadd9c82ef50e8de67bdd4c)**, [`q4_k_m`](https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF/blob/b82fb7382639d97b38fa7672e526c760c2fb358e/Qwen3-Coder-Next-Q4_K_M/Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf) | `qwen3_next` | compared |
| `qwen3-next:80b` | [`bf16`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/tree/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7), **[`fp8`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-FP8/tree/c5f5f263bdd5cc134092897864e8905d8fe7b928)**, [`q4_k_m`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF/blob/4c8630cf7af926a9c5095cb4bbbbc65d36e20f77/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf) | `qwen3_next` | compared |
| `qwen3-coder:30b` | [`bf16`](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/tree/b2cff646eb4bb1d68355c01b18ae02e7cf42d120), **[`fp8`](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8/tree/dcaee4d4dfc5ee71ad501f01f530e5652438fde0)**, [`q4_k_m`](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf) (unsloth) | `qwen3_moe` | compared |
| `qwen3:30b` | [`bf16`](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39), **[`fp8`](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/tree/d206ba732169f29bb77fbf80fc2c4b81d4d30782)**, [`q4_k_m`](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/blob/e4d4bafdfb96a411a163846265362aceb0b9c63a/Qwen3-30B-A3B-Q4_K_M.gguf) | `qwen3_moe` | compared |
| `qwen3:8b` | **[`bf16`](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)**, [`fp8`](https://huggingface.co/Qwen/Qwen3-8B-FP8/tree/220b46e3b2180893580a4454f21f22d3ebb187d3), [`q4_k_m`](https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf) | `qwen3` | compared |
| `qwen3:4b` | **[`bf16`](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)**, [`fp8`](https://huggingface.co/Qwen/Qwen3-4B-FP8/tree/96b30dc13593a244a5e59e84687309f53c375cfa), [`q4_k_m`](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf) | `qwen3` | compared |
| `qwen3:32b` | [`bf16`](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137), **[`fp8`](https://huggingface.co/Qwen/Qwen3-32B-FP8/tree/aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df)**, [`q4_k_m`](https://huggingface.co/Qwen/Qwen3-32B-GGUF/blob/938a7432affaec9157f883a87164e2646ae17555/Qwen3-32B-Q4_K_M.gguf) | `qwen3` | compared |
| `qwen3:14b` | [`bf16`](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18), **[`fp8`](https://huggingface.co/Qwen/Qwen3-14B-FP8/tree/9a283b4a5efbc09ce247e0ae5b02b744739e525a)**, [`q4_k_m`](https://huggingface.co/Qwen/Qwen3-14B-GGUF/blob/530227a7d994db8eca5ab5ced2fb692b614357fd/Qwen3-14B-Q4_K_M.gguf) | `qwen3` | compared |
| `qwen3:1.7b` | **[`bf16`](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)**, [`fp8`](https://huggingface.co/Qwen/Qwen3-1.7B-FP8/tree/1641e6c1b620b7ed7e8711b443990429a23b1b99), [`q4_k_m`](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/blob/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf) (unsloth) | `qwen3` | compared |
| `qwen3:0.6b` | **[`bf16`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)**, [`fp8`](https://huggingface.co/Qwen/Qwen3-0.6B-FP8/tree/e5be08033360965ceca7b0ffd72d521a51331ce0), [`q4_k_m`](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf) (unsloth) | `qwen3` | compared |
| `qwq:32b` | **[`bf16`](https://huggingface.co/Qwen/QwQ-32B/tree/976055f8c83f394f35dbd3ab09a285a984907bd0)**, [`q8_0`](https://huggingface.co/Qwen/QwQ-32B-GGUF/blob/8728e66249190b78dee8404869827328527f6b3b/qwq-32b-q8_0.gguf), [`q4_k_m`](https://huggingface.co/Qwen/QwQ-32B-GGUF/blob/8728e66249190b78dee8404869827328527f6b3b/qwq-32b-q4_k_m.gguf) | `qwen2` | compared |
| `ling3.0-tiny:7.9b` | **[`bf16`](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481)**, [`fp8`](https://huggingface.co/inclusionAI/Ling-3.0-tiny-fp8/tree/2eaebc694fb57008b7a865d144dd3d5c8f943ed9), [`q4_k_m`](https://huggingface.co/inclusionAI/Ling-3.0-tiny-GGUF/blob/01b850e29ed5b44e2b810160ff980a9bb353296f/Ling-3.0-tiny-Q4_K_M.gguf) | `bailing_hybrid` | compared |
| `ring-mini-linear2.0:16b` | **[`bf16`](https://huggingface.co/inclusionAI/Ring-mini-linear-2.0/tree/01e368418a49a712bc1558ff302f0e97a714c0f5)** | `bailing_moe_linear` | compared |
| `ling-mini2.0:16b` | **[`bf16`](https://huggingface.co/inclusionAI/Ling-mini-2.0/tree/a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab)**, [`q8_0`](https://huggingface.co/inclusionAI/Ling-mini-2.0-GGUF/blob/eaf4868610e601298e6f00381b2f7e6946a0e432/Ling-mini-2.0-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/inclusionAI/Ling-mini-2.0-GGUF/blob/eaf4868610e601298e6f00381b2f7e6946a0e432/Ling-mini-2.0-Q4_K_M.gguf) | `bailing_moe` | compared |
| `ling-lite1.5:17b` | **[`bf16`](https://huggingface.co/inclusionAI/Ling-lite-1.5/tree/ef1ac33ce4c3dca4bc01873b2030e6a264c5ef99)** | `bailing_moe` | compared |
| `ling-lite:17b` | **[`bf16`](https://huggingface.co/inclusionAI/Ling-lite/tree/d80333a0f637caa11a37629af46e0c0cf387de45)** | `bailing_moe` | compared |
| `trinity-nano-preview:6.1b` | **[`bf16`](https://huggingface.co/arcee-ai/Trinity-Nano-Preview/tree/e2ef4a3bebfb265283736454a24c8fb07cd30e75)**, [`q8_0`](https://huggingface.co/arcee-ai/Trinity-Nano-Preview-GGUF/blob/2aa08593b79242d224da0215fb36924dcc0f87ea/Trinity-Nano-Preview-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/arcee-ai/Trinity-Nano-Preview-GGUF/blob/2aa08593b79242d224da0215fb36924dcc0f87ea/Trinity-Nano-Preview-Q4_K_M.gguf) | `afmoe` | compared |
| `trinity-mini:26b` | **[`bf16`](https://huggingface.co/arcee-ai/Trinity-Mini/tree/e7fa016763d03089ab547c9ee19044980073669b)**, [`q8_0`](https://huggingface.co/arcee-ai/Trinity-Mini-GGUF/blob/a11737ef4b6f89d958d3f6ab670a9aa26e4b8ad7/Trinity-Mini-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/arcee-ai/Trinity-Mini-GGUF/blob/a11737ef4b6f89d958d3f6ab670a9aa26e4b8ad7/Trinity-Mini-Q4_K_M.gguf) | `afmoe` | compared |
| `afm:4.5b` | **[`bf16`](https://huggingface.co/arcee-ai/AFM-4.5B/tree/e84d19711eca5817c1608cb344d931bf05c966dd)**, [`q8_0`](https://huggingface.co/arcee-ai/AFM-4.5B-GGUF/blob/741fded55739927f94be7934a174c2bcfc751969/AFM-4.5B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/arcee-ai/AFM-4.5B-GGUF/blob/741fded55739927f94be7934a174c2bcfc751969/AFM-4.5B-Q4_K_M.gguf) | `arcee` | compared |
| `ernie4.5:21b` | **[`bf16`](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT/tree/87db95487941cb39592ee0abca3b9155a6d19c5c)**, [`q8_0`](https://huggingface.co/unsloth/ERNIE-4.5-21B-A3B-PT-GGUF/blob/de45a831ceac3c876bb63f39bc60406a7d07e3bb/ERNIE-4.5-21B-A3B-PT-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/ERNIE-4.5-21B-A3B-PT-GGUF/blob/de45a831ceac3c876bb63f39bc60406a7d07e3bb/ERNIE-4.5-21B-A3B-PT-Q4_K_M.gguf) (unsloth) | `ernie4_5_moe` | compared |
| `ernie4.5:0.3b` | **[`bf16`](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT/tree/b565cf6caebdb7a1eadf00100857b1ed5e044f12)**, [`q8_0`](https://huggingface.co/unsloth/ERNIE-4.5-0.3B-PT-GGUF/blob/32b9743ef4cb56af53d71a6ab4b822d191ccb4fc/ERNIE-4.5-0.3B-PT-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/ERNIE-4.5-0.3B-PT-GGUF/blob/32b9743ef4cb56af53d71a6ab4b822d191ccb4fc/ERNIE-4.5-0.3B-PT-Q4_K_M.gguf) (unsloth) | `ernie4_5` | compared |
| `param2-thinking:17b` | **[`q8_0`](https://huggingface.co/arunmcops/Param2-17B-A2.4B-Thinking-GGUF/blob/2245b8460a7956d2153815b7495880a804c1ae5a/Param2-17B-A2.4B-Thinking-Q8_0.gguf)** (arunmcops), [`q4_k_m`](https://huggingface.co/arunmcops/Param2-17B-A2.4B-Thinking-GGUF/blob/2245b8460a7956d2153815b7495880a804c1ae5a/Param2-17B-A2.4B-Thinking-Q4_K_M.gguf) (arunmcops) | `param2moe` | compared |
| `param1:2.9b` | **[`q8_0`](https://huggingface.co/arunmcops/Param-1-2.9B-Instruct-GGUF/blob/36bfaad11e8c494d982517f48e004de641def42f/Param-1-2.9B-Instruct-Q8_0.gguf)** (arunmcops), [`q4_k_m`](https://huggingface.co/arunmcops/Param-1-2.9B-Instruct-GGUF/blob/36bfaad11e8c494d982517f48e004de641def42f/Param-1-2.9B-Instruct-Q4_K_M.gguf) (arunmcops) | `parambharatgen` | compared |
| `seed-oss:36b` | **[`bf16`](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct/tree/811c816cef800da6502fd2d8c6e2f133a62d8e91)**, [`q8_0`](https://huggingface.co/unsloth/Seed-OSS-36B-Instruct-GGUF/blob/6403aa019fffb2d698433e3aed271d8962e28a58/Seed-OSS-36B-Instruct-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Seed-OSS-36B-Instruct-GGUF/blob/6403aa019fffb2d698433e3aed271d8962e28a58/Seed-OSS-36B-Instruct-Q4_K_M.gguf) (unsloth) | `seed_oss` | compared |
| `seed-coder:8b` | **[`bf16`](https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Instruct/tree/1c5af72afa21c22c9272a0b60a3a404195e88fcd)**, [`q8_0`](https://huggingface.co/unsloth/Seed-Coder-8B-Instruct-GGUF/blob/d94c768a507fc138c3b792b7a65a4db8938a0f15/Seed-Coder-8B-Instruct-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Seed-Coder-8B-Instruct-GGUF/blob/d94c768a507fc138c3b792b7a65a4db8938a0f15/Seed-Coder-8B-Instruct-Q4_K_M.gguf) (unsloth) | `llama` | compared |
| `academic-ds:9b` | **[`bf16`](https://huggingface.co/ByteDance-Seed/academic-ds-9B/tree/2a205727f616995ad4aba57806f8e2d0d2f28743)** | `deepseek_v3` | compared |
| `xing4.0:29b` | [`bf16`](https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B/tree/5da69480f442c90d452124f821a36c5ffe5f7fc8), **[`fp8`](https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B-FP8/tree/163fe4905b568af69fc88c2537157e5072f64116)** | `xing4_0` | compared |
| `north-mini-code1.0:30b` | [`bf16`](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/tree/d11e61a842617a22dc328552fa5bb86231ee4f37), **[`fp8`](https://huggingface.co/CohereLabs/North-Mini-Code-1.0-fp8/tree/736dde3c255d7726551e6e12af59967f08a20eb6)** | `cohere2_moe` | compared |
| `tiny-aya-global:3.4b` | **[`bf16`](https://huggingface.co/1-800-LLMs/tiny-aya-global/tree/6ca951521be5148dec4e679f7cab4aca5362c523)** (1-800-LLMs), [`q8_0`](https://huggingface.co/CohereLabs/tiny-aya-global-GGUF/blob/a602ea7eeec3a4ad6f77a1b8cf6a53512824922b/tiny-aya-global-q8_0.gguf), [`q4_k_m`](https://huggingface.co/CohereLabs/tiny-aya-global-GGUF/blob/a602ea7eeec3a4ad6f77a1b8cf6a53512824922b/tiny-aya-global-q4_k_m.gguf) | `cohere2` | compared |
| `gemma4:12b` | **[`bf16`](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d)**, [`q8_0`](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/blob/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q8_0.gguf) (unsloth), [`q4_0`](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/blob/29d097773436b69ff9feafd636ab4cf873786537/gemma-4-12b-it-qat-q4_0.gguf) | `gemma4_unified` | compared |
| `gemma4:31b` | **[`bf16`](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475)**, [`q8_0`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/blob/c1ac76e99d5513b141e8adde7288b85c3f9c32ec/gemma-4-31B-it-Q8_0.gguf) (unsloth), [`q4_0`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf/blob/59dde24573e7e61570dba08b18a2e1fe246955ed/gemma-4-31B_q4_0-it.gguf) | `gemma4` | compared |
| `gemma4:26b` | **[`bf16`](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52)**, [`q8_0`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-Q8_0.gguf) (unsloth), [`q4_0`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/blob/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf) | `gemma4` | compared |
| `gemma4:e4b` | **[`bf16`](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c)**, [`q8_0`](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q8_0.gguf) (unsloth), [`q4_0`](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf/blob/4b4a2c1d584be7264f87aac328a1bc739ce81b6c/gemma-4-E4B_q4_0-it.gguf) | `gemma4` | compared |
| `gemma4:e2b` | **[`bf16`](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37)**, [`q8_0`](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/blob/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-Q8_0.gguf) (unsloth), [`q4_0`](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/675cff42a74c774d6cb76f76d8eacb49b48c9b93/gemma-4-E2B_q4_0-it.gguf) | `gemma4` | compared |
| `gemma3:270m` | **[`bf16`](https://huggingface.co/unsloth/gemma-3-270m-it/tree/23cf460f6bb16954176b3ddcc8d4f250501458a9)** (unsloth), [`q8_0`](https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/blob/c90975dbd40c0c7b275fefaae758c3415c906238/gemma-3-270m-it-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/blob/c90975dbd40c0c7b275fefaae758c3415c906238/gemma-3-270m-it-Q4_K_M.gguf) (unsloth) | `gemma3` | compared |
| `gemma3n:e2b` | **[`bf16`](https://huggingface.co/unsloth/gemma-3n-E2B-it/tree/c4291af6285b4f90d88bdf6f9a634a8d2f262cc8)** (unsloth), [`q8_0`](https://huggingface.co/unsloth/gemma-3n-E2B-it-GGUF/blob/d7bd20d510eff26f3f95260c50f032fee8931a35/gemma-3n-E2B-it-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/gemma-3n-E2B-it-GGUF/blob/d7bd20d510eff26f3f95260c50f032fee8931a35/gemma-3n-E2B-it-Q4_K_M.gguf) (unsloth) | `gemma3n` | compared |
| `gemma3n:e4b` | **[`bf16`](https://huggingface.co/unsloth/gemma-3n-E4B-it/tree/45e9fb1dd0e34db5ff9db1f43a49ac5d8e8b8778)** (unsloth), [`q8_0`](https://huggingface.co/unsloth/gemma-3n-E4B-it-GGUF/blob/90fa8b0e431faeae50c305828bc260d6f71720e1/gemma-3n-E4B-it-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/gemma-3n-E4B-it-GGUF/blob/90fa8b0e431faeae50c305828bc260d6f71720e1/gemma-3n-E4B-it-Q4_K_M.gguf) (unsloth) | `gemma3n` | compared |
| `gemma3:1b` | **[`bf16`](https://huggingface.co/unsloth/gemma-3-1b-it/tree/5b11413a10db4e486ef16a20101fd028f8f2499c)** (unsloth), [`q8_0`](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/blob/f0b45be0aac41bd6a100a4b5734cad5f67255bfb/gemma-3-1b-it-Q8_0.gguf) (unsloth), [`q4_0`](https://huggingface.co/ggml-org/gemma-3-1b-it-qat-GGUF/blob/c2531de7eec944fecd05bb2c23804c50d5a915c4/gemma-3-1b-it-qat-Q4_0.gguf) (ggml-org) | `gemma3` | compared |
| `gemma3:12b` | **[`bf16`](https://huggingface.co/unsloth/gemma-3-12b-it/tree/9478e665381f42974aa06177b019352fb6291876)** (unsloth), [`q8_0`](https://huggingface.co/unsloth/gemma-3-12b-it-GGUF/blob/d15e4c7dc21dc55d56bf8549db57a71ad8a2a35d/gemma-3-12b-it-Q8_0.gguf) (unsloth), [`q4_0`](https://huggingface.co/unsloth/gemma-3-12b-it-qat-GGUF/blob/858acec7ec0541a46c39985c95d3b52d8f3ab183/gemma-3-12b-it-qat-Q4_0.gguf) (unsloth) | `gemma3` | compared |
| `gemma3:4b` | **[`bf16`](https://huggingface.co/unsloth/gemma-3-4b-it/tree/bf46152c47f5dd20b896357cb51abc4c03b8ee8c)** (unsloth), [`q8_0`](https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/blob/5a3566e716d80f709ed7b79817eaf7733d2a1fce/gemma-3-4b-it-Q8_0.gguf) (unsloth), [`q4_0`](https://huggingface.co/unsloth/gemma-3-4b-it-qat-GGUF/blob/165f274ab15d1c7c8fa8ba7336e64666f4d4151c/gemma-3-4b-it-qat-Q4_0.gguf) (unsloth) | `gemma3` | compared |
| `openpangu-r:72b` | **[`bf16`](https://huggingface.co/openpangu/openPangu-R-72B-2512/tree/852816e897213c9f55c5715cd9bf75d0d0791560)** | `PanguProMoE` | compared |
| `openpangu-embedded-v1.1:1b` | **[`bf16`](https://huggingface.co/openpangu/openPangu-Embedded-1B-V1.1/tree/15303183d77bc735f5f5cceb317d4d904d716cad)** | `PanguEmbedded` | compared |
| `smollm3:3b` | **[`bf16`](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/fcdab600285a1a9288ed2b08a38e2499bb9cca79)**, [`q8_0`](https://huggingface.co/unsloth/SmolLM3-3B-GGUF/blob/a7bc17204c8a326d6bd6e466e076959eddae2025/SmolLM3-3B-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/SmolLM3-3B-GGUF/blob/a7bc17204c8a326d6bd6e466e076959eddae2025/SmolLM3-3B-Q4_K_M.gguf) (unsloth) | `smollm3` | compared |
| `granite4.2:8b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.2-8b/tree/a7042144125ce5ae64f89610e8289647fc000b9a)**, [`fp8`](https://huggingface.co/ibm-granite/granite-4.2-8b-fp8/tree/6eb3735036ce2010f4ec8319820172a1c06508d7), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/blob/40810e10af3567962da08f06a982d795f4238bd5/granite-4.2-8b-Q4_K_M.gguf) | `granite` | compared |
| `granite4.2:3b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.2-3b/tree/4e9c275e232f10211ec88644d106a1f6a1b60e06)**, [`fp8`](https://huggingface.co/ibm-granite/granite-4.2-3b-fp8/tree/579eab44700093cf415d70534060b653dc4d6b45), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/blob/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q4_K_M.gguf) | `granite` | compared |
| `granite4.2:30b` | [`bf16`](https://huggingface.co/ibm-granite/granite-4.2-30b/tree/9e668ce1c538387ef24d3644e9b0606647762636), **[`fp8`](https://huggingface.co/ibm-granite/granite-4.2-30b-fp8/tree/bee6d7463fd7064455f59ac480a3fcdcae5cb801)**, [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/blob/b9528693a048ec5dd5a93a5ffd08595e71aa66b7/granite-4.2-30b-Q4_K_M.gguf) | `granite` | compared |
| `granite-swash:3b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-swash-3b-a600m/tree/568a94fcfeff42a8cab9ee2ffea89fde12071282)** | `granitemoe_swa` | compared |
| `granite-swash:2b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-swash-2b/tree/af1e3227100b61088eead48389ab5409b5d0e39c)** | `granite_swa` | compared |
| `granite4.1:8b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.1-8b/tree/1504002f650e656a0a3789d99574df12e3e94ed0)**, [`fp8`](https://huggingface.co/ibm-granite/granite-4.1-8b-fp8/tree/070021b3608433b6107a00733d561c9779b9937e), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.1-8b-GGUF/blob/865b82c2e7970d82e3731278c88c57ae7138359c/granite-4.1-8b-Q4_K_M.gguf) | `granite` | compared |
| `granite4.1:3b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.1-3b/tree/c0650403e44e78ec0262dab1c90914c65b196c4e)**, [`fp8`](https://huggingface.co/ibm-granite/granite-4.1-3b-fp8/tree/cb2c6e010b2ab22a6f02b36a2751ca1ee6fc05f5), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.1-3b-GGUF/blob/ab4701481089b58a082ef63cc1cee738887293ff/granite-4.1-3b-Q4_K_M.gguf) | `granite` | compared |
| `granite4.1:30b` | [`bf16`](https://huggingface.co/ibm-granite/granite-4.1-30b/tree/4fae6278f7132abf5e971f9de49ebbad09c54cce), **[`fp8`](https://huggingface.co/ibm-granite/granite-4.1-30b-fp8/tree/aa99937ea2b8acf605601a0789ad2daea26b4c7e)**, [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.1-30b-GGUF/blob/26a44ffe9923eea39af3ad811b56c9b0071e4347/granite-4.1-30b-Q4_K_M.gguf) | `granite` | compared |
| `granite4.0-h:350m` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.0-h-350m/tree/3b17b717b8f2f5d305b0a92c1491e239aeda19c8)**, [`q8_0`](https://huggingface.co/ibm-granite/granite-4.0-h-350m-GGUF/blob/ddc201ef6faff3b04a26f28055fe61cba9a8f9e7/granite-4.0-h-350m-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.0-h-350m-GGUF/blob/ddc201ef6faff3b04a26f28055fe61cba9a8f9e7/granite-4.0-h-350m-Q4_K_M.gguf) | `granitemoehybrid` | compared |
| `granite4.0-h:1b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.0-h-1b/tree/d18cca4c121edb87d022116d281ce212c9136f57)**, [`q8_0`](https://huggingface.co/ibm-granite/granite-4.0-h-1b-GGUF/blob/408580999f394d67b425c1e99ae9fe4a540c9672/granite-4.0-h-1b-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.0-h-1b-GGUF/blob/408580999f394d67b425c1e99ae9fe4a540c9672/granite-4.0-h-1b-Q4_K_M.gguf) | `granitemoehybrid` | compared |
| `granite4.0:350m` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.0-350m/tree/bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2)**, [`q8_0`](https://huggingface.co/ibm-granite/granite-4.0-350m-GGUF/blob/e9eb7109c8415b16669bb0a2207c151babc4d18a/granite-4.0-350m-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.0-350m-GGUF/blob/e9eb7109c8415b16669bb0a2207c151babc4d18a/granite-4.0-350m-Q4_K_M.gguf) | `granitemoehybrid` | compared |
| `granite4.0:1b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.0-1b/tree/6a7381ba1f54d684ff508d991aeb7dc580157103)**, [`q8_0`](https://huggingface.co/ibm-granite/granite-4.0-1b-GGUF/blob/638f3dd95f5183fadecdc7b57064b5f7eb6f8b87/granite-4.0-1b-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.0-1b-GGUF/blob/638f3dd95f5183fadecdc7b57064b5f7eb6f8b87/granite-4.0-1b-Q4_K_M.gguf) | `granitemoehybrid` | compared |
| `granite4.0-micro:3.4b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.0-micro/tree/56111ae135df9c53a78c99028e7bc24035a9e979)**, [`q8_0`](https://huggingface.co/ibm-granite/granite-4.0-micro-GGUF/blob/55cded3dcb8ab9f0fdd5373f4e960ffb7fda1c61/granite-4.0-micro-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.0-micro-GGUF/blob/55cded3dcb8ab9f0fdd5373f4e960ffb7fda1c61/granite-4.0-micro-Q4_K_M.gguf) | `granitemoehybrid` | compared |
| `granite4.0-h-tiny:6.9b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.0-h-tiny/tree/791e0d3d28c86e106c9b6e0b4cecdee0375b6124)**, [`q8_0`](https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/blob/240a43d5efe7bdcfa4205b0019bb95e4cc6e5315/granite-4.0-h-tiny-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/blob/240a43d5efe7bdcfa4205b0019bb95e4cc6e5315/granite-4.0-h-tiny-Q4_K_M.gguf) | `granitemoehybrid` | compared |
| `granite4.0-h-small:32b` | [`bf16`](https://huggingface.co/ibm-granite/granite-4.0-h-small/tree/b8c0982bab7fde4eb48110f5a069527c008fab39), **[`fp8`](https://huggingface.co/ibm-granite/granite-4.0-h-small-FP8/tree/9e3273d970f0dfb1425b755c12378d937762a3c2)**, [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/blob/6522095069a86fc3186b8632850e4373dd850cac/granite-4.0-h-small-Q4_K_M.gguf) | `granitemoehybrid` | compared |
| `granite4.0-h-micro:3.2b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-4.0-h-micro/tree/d5f01a3ea75f088947be3aae039f4ad52837dfde)**, [`q8_0`](https://huggingface.co/ibm-granite/granite-4.0-h-micro-GGUF/blob/4a3531463f3d8d2294ee6f629e2f691f15f8f5c3/granite-4.0-h-micro-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-4.0-h-micro-GGUF/blob/4a3531463f3d8d2294ee6f629e2f691f15f8f5c3/granite-4.0-h-micro-Q4_K_M.gguf) | `granitemoehybrid` | compared |
| `granite3.3:8b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct/tree/51dd4bc2ade4059a6bd87649d68aa11e4fb2529b)**, [`fp8`](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct-FP8/tree/4b5990b8d402a75febe0086abbf1e490af494e3d), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct-GGUF/blob/e40e9dd739c7be00fa965c16ce167088190ce114/granite-3.3-8b-instruct-Q4_K_M.gguf) | `granite` | compared |
| `granite3.3:2b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct/tree/707f574c62054322f6b5b04b6d075f0a8f05e0f0)**, [`q8_0`](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct-GGUF/blob/7cdf86ccd1f1bb3491c9b7017b033f2e51367397/granite-3.3-2b-instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct-GGUF/blob/7cdf86ccd1f1bb3491c9b7017b033f2e51367397/granite-3.3-2b-instruct-Q4_K_M.gguf) | `granite` | compared |
| `granite3.2:8b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-3.2-8b-instruct/tree/610d8c6ee9c84ce51f6dfd7bc5c0215d95d49695)** | `granite` | compared |
| `granite3.2:2b` | **[`bf16`](https://huggingface.co/ibm-granite/granite-3.2-2b-instruct/tree/641593c3b25bec0b1efe9f0f7d7a67f7243f86a3)** | `granite` | compared |
| `spark-x2.6:4b` | **[`bf16`](https://huggingface.co/XHToken/Spark-X2.6-4B/tree/12ccdad6047e5a42fc84915b73ec854b50b6cba5)**, [`fp8`](https://huggingface.co/XHToken/Spark-X2.6-4B-FP8/tree/b0065cff38594d3a5e265a5ed12cfb552b179b7c), [`q4_k_m`](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF/blob/0a9d1b456a1d36262a7f2bf2196ca9458ce5b314/Spark-X2.6-4B-Q4_K_M.gguf) | `spark2_5` | compared |
| `spark-x2.6:1.7b` | **[`bf16`](https://huggingface.co/XHToken/Spark-X2.6-1.7B/tree/68502687140ab16c523253f667bc9c74265da7e0)**, [`fp8`](https://huggingface.co/XHToken/Spark-X2.6-1.7B-FP8/tree/6370856b715710e3439b98f1fc74afc457c9c92f), [`q4_k_m`](https://huggingface.co/XHToken/Spark-X2.6-1.7B-GGUF/blob/547ea7e236a6021ff027eab8e393f1bc38b6de81/Spark-X2.6-1.7B-Q4_K_M.gguf) | `spark2_5` | compared |
| `spark-x2.5:4b` | **[`bf16`](https://huggingface.co/XHToken/Spark-X2.5-4B/tree/607bb1f124c3fa3377fdb01a636ef1b76acf7e00)**, [`fp8`](https://huggingface.co/XHToken/Spark-X2.5-4B-FP8/tree/e186ce2d5a0442e1e42cad45e0c65907b84fc34c), [`q4_k_m`](https://huggingface.co/XHToken/Spark-X2.5-4B-GGUF/blob/54bbe6ab3cecc6e75d3890380dbd77e142b3627d/Spark-X2.5-4B-Q4_K_M.gguf) | `spark2_5` | compared |
| `spark-x2.5:1.7b` | **[`bf16`](https://huggingface.co/XHToken/Spark-X2.5-1.7B/tree/7552f08b85980cb9fe68c29213554293cb79bc07)**, [`fp8`](https://huggingface.co/XHToken/Spark-X2.5-1.7B-FP8/tree/00dd72f9bae07f55b5aed8d7b208e58c1bd7fe72), [`q4_k_m`](https://huggingface.co/XHToken/Spark-X2.5-1.7B-GGUF/blob/10fda371165001fdf5278b26495dea0257a06457/Spark-X2.5-1.7B-Q4_K_M.gguf) | `spark2_5` | compared |
| `k2-horizon-mova:36b` | [`bf16`](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B/tree/920c221b923a368a4d293c4652f6686b4c7fdb13), **[`fp8`](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B-FP8/tree/870e59892cb5385062af158434b749ce6a839d9f)**, [`q4_k_m`](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B-GGUF/blob/0dcdc277c72c7e6d9c8fae582c63d658f030f2d1/K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf) | `k2_horizon` | compared |
| `k2-horizon:7b` | **[`bf16`](https://huggingface.co/IFM/K2-Horizon-7B/tree/5f69be4e0de6f98024536b997f19ec19b547d852)**, [`fp8`](https://huggingface.co/IFM/K2-Horizon-7B-FP8/tree/b28e154a3386d42efb5dc4e28f2f4bd981429865), [`q4_k_m`](https://huggingface.co/IFM/K2-Horizon-7B-GGUF/blob/e8af51bf1a8cd34d52cd3c824301cfcb8565324b/K2-Horizon-7B-Q4_K_M.gguf) | `k2_horizon` | compared |
| `k2-horizon:32b` | [`bf16`](https://huggingface.co/IFM/K2-Horizon-32B/tree/9ab212bfa8bb1861198e3085637dd166e614a538), **[`fp8`](https://huggingface.co/IFM/K2-Horizon-32B-FP8/tree/77325fe62810ee52cab0f417f6c19cf8002a02be)**, [`q4_k_m`](https://huggingface.co/IFM/K2-Horizon-32B-GGUF/blob/8e8e7665875e07e2b6bc059b042c701ecac94a59/K2-Horizon-32B-Q4_K_M.gguf) | `k2_horizon` | compared |
| `k2-horizon:3.7b` | **[`bf16`](https://huggingface.co/IFM/K2-Horizon-3.7B/tree/be17816c7c029f94a87ffd45602019cc1dfc750c)**, [`q8_0`](https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF/blob/74c97de35ddd0fbbd6f32dbfd8b39b18cf69e04b/K2-Horizon-4B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF/blob/74c97de35ddd0fbbd6f32dbfd8b39b18cf69e04b/K2-Horizon-4B-Q4_K_M.gguf) | `k2_horizon` | compared |
| `k2-horizon:0.9b` | **[`bf16`](https://huggingface.co/IFM/K2-Horizon-0.9B/tree/d667db32e733f611f7451679bda97bbd1baa710f)**, [`q8_0`](https://huggingface.co/IFM/K2-Horizon-0.9B-GGUF/blob/8935f25e917bdae94fb0878ca73811cf5503ffd1/K2-Horizon-1B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/IFM/K2-Horizon-0.9B-GGUF/blob/8935f25e917bdae94fb0878ca73811cf5503ffd1/K2-Horizon-1B-Q4_K_M.gguf) | `k2_horizon` | compared |
| `joyai-llm-flash:49b` | [`bf16`](https://huggingface.co/jdopensource/JoyAI-LLM-Flash/tree/8d31d53f43de15f3bd5e34fea03bd8e186611fc8), **[`fp8`](https://huggingface.co/jdopensource/JoyAI-LLM-Flash-FP8/tree/b8fbd0987c0b9ef6a7e9bdaeabe219d0bfd3907b)** | `joyai_llm_flash` | compared |
| `mellum2.1:12b` | **[`bf16`](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct/tree/f9626ec67e04619c0a7af7db7ee6c4aa576440a2)**, [`q8_0`](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF/blob/a7b59537ac5f9405d641b1dbef6ba3a6ba8c0ab1/Mellum2.1-12B-A2.5B-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF/blob/a7b59537ac5f9405d641b1dbef6ba3a6ba8c0ab1/Mellum2.1-12B-A2.5B-Instruct-Q4_K_M.gguf) | `mellum` | compared |
| `mellum2.1-thinking:12b` | **[`bf16`](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking/tree/92ddae9fc7665e9f801d141d2e5a6b2caf2460c4)**, [`q8_0`](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF/blob/42f68c5f53975b7b88bd6dca61161ae88dc3c149/Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF/blob/42f68c5f53975b7b88bd6dca61161ae88dc3c149/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf) | `mellum` | compared |
| `mellum-base:4b` | **[`bf16`](https://huggingface.co/JetBrains/Mellum-4b-base/tree/83cce2605fbdf6a3868627e9b0a5924e0072b94d)**, [`q8_0`](https://huggingface.co/JetBrains/Mellum-4b-base-gguf/blob/7000183cb129702bb2b66485c11f6141771dd6a8/mellum-4b-base.Q8_0.gguf) | `llama` | compared |
| `kanana2:3b` | **[`bf16`](https://huggingface.co/kakaocorp/kanana-2-3b-instruct/tree/6a5d7889964c4c590299d16e309eabab1f73f8a9)** | `qwen3` | compared |
| `kanana2:1.3b` | **[`bf16`](https://huggingface.co/kakaocorp/kanana-2-1.3b-instruct/tree/bf4786aa2a1908adce942d53976270132732f720)** | `kanana2_tiny` | compared |
| `kanana2:30b` | **[`bf16`](https://huggingface.co/kakaocorp/kanana-2-30b-a3b-instruct-2601/tree/4a781fe5027da4af8d8208cb21bc5108b913bb62)** | `deepseek_v3` | compared |
| `kanana1.5:15.7b` | **[`bf16`](https://huggingface.co/kakaocorp/kanana-1.5-15.7b-a3b-instruct/tree/df9d415c38e198149a65957cb4dec6cf2a7ba162)** | `mixtral` | compared |
| `kanana1.5:8b` | **[`bf16`](https://huggingface.co/kakaocorp/kanana-1.5-8b-instruct-2505/tree/c963a5f4f6496c749f94064a20b33028b0db9f19)** | `llama` | compared |
| `kanana1.5:2.1b` | **[`bf16`](https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505/tree/7df4bc35ccd610e451809d7106e1c3cf82bfd44c)** | `llama` | compared |
| `raon1-mini:29b` | **[`mxfp8`](https://huggingface.co/KRAFTON/Raon-1-mini/tree/cbb5887d8e04eb8f24b587f23e4947abb8f9bb9c)**, [`q4_k_m`](https://huggingface.co/KRAFTON/Raon-1-mini-gguf/blob/ff44f2890c82a1e6090bce0a54804edc8b0a47cb/raon-1-mini-Q4_K_M.gguf) | `raon1_mini` | compared |
| `raon1-nano:3.5b` | **[`bf16`](https://huggingface.co/KRAFTON/Raon-1-nano/tree/b2ad9e4ba2e3462e903b9b60cb2068c5ecd63bbb)**, [`q8_0`](https://huggingface.co/KRAFTON/Raon-1-nano-gguf/blob/680b8f82004a5de0a0726c8611739baeb20bea3a/raon-1-nano-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/KRAFTON/Raon-1-nano-gguf/blob/680b8f82004a5de0a0726c8611739baeb20bea3a/raon-1-nano-Q4_K_M.gguf) | `raon1_nano` | compared |
| `exaone4.5:33b` | [`bf16`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B/tree/570aa4b15a4f45ba1133072b45f50198f6e3b4fd), **[`fp8`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B-FP8/tree/69570ad5d9a5159816ef267f2f4d37e36447f1be)**, [`q4_k_m`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B-GGUF/blob/0e969634ef24db05151b435970297a6dee634b7e/EXAONE-4.5-33B-Q4_K_M.gguf) | `exaone4_5` | compared |
| `exaone4.0:32b` | [`bf16`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B/tree/a1d54d1c148c30881ed27e035b650da489b51b92), **[`fp8`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B-FP8/tree/6a5e41ceba603b47b593cffa1dae8b70947bc819)**, [`q4_k_m`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B-GGUF/blob/b390c77d8be64849356ff7bc6213c8049b5a34b2/EXAONE-4.0-32B-Q4_K_M.gguf) | `exaone4` | compared |
| `exaone4.0:1.2b` | **[`bf16`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B/tree/3abf2810673c7c0778df64a73c2d52eab32d91c4)**, [`fp8`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B-FP8/tree/7a81ddc21b34a54777679de80f2e159c588be076), [`q4_k_m`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF/blob/162446400ea4596377a3ce1d3ddffa32971af0a6/EXAONE-4.0-1.2B-Q4_K_M.gguf) | `exaone4` | compared |
| `exaone-deep:7.8b` | **[`bf16`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-7.8B/tree/8a120673fc7309b55be2175a2e61f9a0839e4f61)**, [`q8_0`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-7.8B-GGUF/blob/b317545742931021fc291324c30cefb649e3dcad/EXAONE-Deep-7.8B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-7.8B-GGUF/blob/b317545742931021fc291324c30cefb649e3dcad/EXAONE-Deep-7.8B-Q4_K_M.gguf) | `exaone` | compared |
| `exaone-deep:32b` | **[`bf16`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-32B/tree/4e9a4c20b6c3f9093777bfe6a98b2be508abb919)**, [`q8_0`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-32B-GGUF/blob/4ba3a5454685aa7fda2b77c62c810879c084d78c/EXAONE-Deep-32B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-32B-GGUF/blob/4ba3a5454685aa7fda2b77c62c810879c084d78c/EXAONE-Deep-32B-Q4_K_M.gguf) | `exaone` | compared |
| `exaone-deep:2.4b` | **[`bf16`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-2.4B/tree/69d80cdf4784e2c182854d83e9b2d02494626a3e)**, [`q8_0`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-2.4B-GGUF/blob/2deb04415c53af469e95704b76df5f9298f99083/EXAONE-Deep-2.4B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-2.4B-GGUF/blob/2deb04415c53af469e95704b76df5f9298f99083/EXAONE-Deep-2.4B-Q4_K_M.gguf) | `exaone` | compared |
| `lfm3:1.7b` | **[`bf16`](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5)**, [`fp8`](https://huggingface.co/LiquidAI/LFM3-1.7B-FP8/tree/874fec9c845b0cdcc06adf38ad3ec2bb910b9e13), [`q4_0`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-QAD-Q4_0.gguf) | `lfm3` | compared |
| `lfm2.5:24b` | [`bf16`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/tree/4d5edc994e9146ba9c02985c126b1c5c10be758e), **[`fp8`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-FP8/tree/f54bf39547fd5b7955abb9fe8d1b151e31fbbddb)**, [`q4_0`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF/blob/d790f111166905bfb36a81e12a403701ac23a1ca/LFM2.5-24B-A2B-QAD-Q4_0.gguf) | `lfm2_moe` | compared |
| `lfm2.5:2.6b` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2.5-2.6B/tree/3048f2902ed66200b45e63a9610e026785fc3607)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/blob/e7caca5d835a3901a8e0d63e94009429bafafdfc/LFM2.5-2.6B-Q8_0.gguf), [`q4_0`](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/blob/e7caca5d835a3901a8e0d63e94009429bafafdfc/LFM2.5-2.6B-QAD-Q4_0.gguf) | `lfm2` | compared |
| `lfm2.5:230m` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2.5-230M/tree/40cb2ad3b3044d5a41eee083a6103c8b523afa45)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF/blob/03502067c64ce32ac4fe87b0cec0310a1a13d3e9/LFM2.5-230M-Q8_0.gguf), [`q4_0`](https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF/blob/03502067c64ce32ac4fe87b0cec0310a1a13d3e9/LFM2.5-230M-QAD-Q4_0.gguf) | `lfm2` | compared |
| `lfm2.5:8b` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/tree/dd83f5cb02aa2938b66bba9a9998d38d0517c1f3)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/blob/49c14831707011e64d70b2ebd8462ba08d608434/LFM2.5-8B-A1B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/blob/49c14831707011e64d70b2ebd8462ba08d608434/LFM2.5-8B-A1B-Q4_K_M.gguf) | `lfm2_moe` | compared |
| `lfm2.5:350m` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2.5-350M/tree/9921cd4d82c0e3986887aa4b376f9446729ef8a3)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/blob/657e078c94084481950a2d555a941481f715536b/LFM2.5-350M-Q8_0.gguf), [`q4_0`](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/blob/657e078c94084481950a2d555a941481f715536b/LFM2.5-350M-QAD-Q4_0.gguf) | `lfm2` | compared |
| `lfm2:24b` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2-24B-A2B/tree/20052c41d2a7ccca3d5325331dd54de0c4d9021e)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/blob/6247d03b87c27c05a258feb5acdfb4d5efbf0bd8/LFM2-24B-A2B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/blob/6247d03b87c27c05a258feb5acdfb4d5efbf0bd8/LFM2-24B-A2B-Q4_K_M.gguf) | `lfm2_moe` | compared |
| `lfm2.5:1.2b` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/tree/b9d816ab510f9a28dca37cb182e9da8b0226e13c)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/blob/8ed288026e23958ad9dfa92d53ed773a8eee7125/LFM2.5-1.2B-Instruct-Q8_0.gguf), [`q4_0`](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/blob/8ed288026e23958ad9dfa92d53ed773a8eee7125/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf) | `lfm2` | compared |
| `lfm2:8b` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2-8B-A1B/tree/7ed1404fdf502a5446c1b67d4fe1533158d6f2ad)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2-8B-A1B-GGUF/blob/145e98524a2ed11d35a45e0080febcee063749b6/LFM2-8B-A1B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/LiquidAI/LFM2-8B-A1B-GGUF/blob/145e98524a2ed11d35a45e0080febcee063749b6/LFM2-8B-A1B-Q4_K_M.gguf) | `lfm2_moe` | compared |
| `lfm2:2.6b` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2-2.6B/tree/36ed799f7024ef169ba92ffe184821835e15cc66)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2-2.6B-GGUF/blob/a759abdc5955d4ca97763e5cb7ff3940589ba898/LFM2-2.6B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/LiquidAI/LFM2-2.6B-GGUF/blob/a759abdc5955d4ca97763e5cb7ff3940589ba898/LFM2-2.6B-Q4_K_M.gguf) | `lfm2` | compared |
| `lfm2:700m` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2-700M/tree/86f49fc9a3800c3a325b7320bde179c318062583)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2-700M-GGUF/blob/fd39e80d7a5ac61494ffff577e61bbbfddbd0d02/LFM2-700M-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/LiquidAI/LFM2-700M-GGUF/blob/fd39e80d7a5ac61494ffff577e61bbbfddbd0d02/LFM2-700M-Q4_K_M.gguf) | `lfm2` | compared |
| `lfm2:350m` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2-350M/tree/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2-350M-GGUF/blob/8fdc9d526b7ed346b19257551b05816c7912ecc2/LFM2-350M-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/LiquidAI/LFM2-350M-GGUF/blob/8fdc9d526b7ed346b19257551b05816c7912ecc2/LFM2-350M-Q4_K_M.gguf) | `lfm2` | compared |
| `lfm2:1.2b` | **[`bf16`](https://huggingface.co/LiquidAI/LFM2-1.2B/tree/40f3da0d0164913923aee9462c23077868b816a3)**, [`q8_0`](https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF/blob/5399e76c648f4eb8c053feb1ab747277dea5bf8b/LFM2-1.2B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF/blob/5399e76c648f4eb8c053feb1ab747277dea5bf8b/LFM2-1.2B-Q4_K_M.gguf) | `lfm2` | compared |
| `llm-jp4.2-thinking:8b` | **[`bf16`](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking/tree/505077473272386be3de44eea539cb3fbda72dc3)**, [`fp8`](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking-FP8/tree/4a2314c1665f617fcfbf5a42e4899ef3758a5dcb), [`q4_k_m`](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking-GGUF/blob/65a67ffcb6a89e8227fde913a473d7eeb86db184/llm-jp-4.2-8b-thinking-Q4_K_M.gguf) | `llama` | compared |
| `muse-glimmer1.5:30b` | **[`bf16`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa)**, [`q8_0`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-Q8_0.gguf) (unsloth) | `muse_glimmer` | compared |
| `muse-glimmer:30b` | **[`bf16`](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1b461a261934254dc8f8a1cdce71687c72498b50)**, [`q8_0`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/blob/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF/blob/b44f1072cf75e918a1b82a3a17b45c4389b076e7/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf) | `muse_glimmer` | compared |
| `aion1.0:2.3b` | **[`bf16`](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B/tree/f0323e118c5b811e53e48601a887d40d00e4acf9)** | `aion_instruct` | compared |
| `phi-tiny-moe:3.8b` | **[`bf16`](https://huggingface.co/microsoft/Phi-tiny-MoE-instruct/tree/2fe50e88d0e2a5a132563815686ea0dcc8e252b5)** | `phimoe` | compared |
| `phi-mini-moe:7.7b` | **[`bf16`](https://huggingface.co/microsoft/Phi-mini-MoE-instruct/tree/f620b32c0d3e8f7e76f57ccdaa88e0df8bc8bfcd)** | `phimoe` | compared |
| `phi4-mini-flash-reasoning:3.9b` | **[`bf16`](https://huggingface.co/microsoft/Phi-4-mini-flash-reasoning/tree/1dff8163d28ec880ca2411c474ddc0a927792810)** | `phi4flash` | compared |
| `bitnet-b1.58:2b` | **[`bitnet`](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/tree/04c3b9ad9361b824064a1f25ea60a8be9599b127)** | `bitnet` | compared |
| `phi4-reasoning:15b` | **[`bf16`](https://huggingface.co/microsoft/Phi-4-reasoning/tree/1de18ec97600877ce63dbf60c73b998da99f0195)**, [`q8_0`](https://huggingface.co/unsloth/Phi-4-reasoning-GGUF/blob/4c494568ce4da7215fc0318e624210000c0b9604/phi-4-reasoning-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Phi-4-reasoning-GGUF/blob/4c494568ce4da7215fc0318e624210000c0b9604/phi-4-reasoning-Q4_K_M.gguf) (unsloth) | `phi3` | compared |
| `phi4-mini:3.8b` | **[`bf16`](https://huggingface.co/microsoft/Phi-4-mini-instruct/tree/cfbefacb99257ffa30c83adab238a50856ac3083)**, [`q8_0`](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/blob/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/blob/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct-Q4_K_M.gguf) (unsloth) | `phi3` | compared |
| `nemochonk-nano-preview:95b` | **[`mxfp4`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18)** | `mistral_large5` | compared |
| `devstral-small2:24b` | **[`fp8`](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512/tree/d9ff3a2e073c5593f4d4fef4513eb067e862839f)**, [`q4_k_m`](https://huggingface.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF/blob/6e458b8add42681bfd023de5eab93637694aaf82/Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf) (unsloth) | `ministral3` | compared |
| `ministral3:8b` | **[`bf16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2)**, [`fp8`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512/tree/d2ff65a33fc5f72d77a65a2bc366feefd44ca320), [`q4_k_m`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/blob/0102285ad796bd99af90f58de616092e5630e970/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf) | `ministral3` | compared |
| `ministral3:3b` | **[`bf16`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f)**, [`fp8`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512/tree/d07744a1b69c36ce86636d90ac03c7ca710d40d4), [`q4_k_m`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/blob/eb599d408350ea2bb60452cb86be7c7b2fc28227/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf) | `ministral3` | compared |
| `ministral3:14b` | [`bf16`](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16/tree/e4cc03482199411cf0051723b3303e2c6a93c8b6), **[`fp8`](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512/tree/d5c22c88d8d86ab6a1eb7a0a804720a111810dee)**, [`q4_k_m`](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/blob/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q4_K_M.gguf) | `ministral3` | compared |
| `magistral-small:24b` | **[`bf16`](https://huggingface.co/unsloth/Magistral-Small-2509/tree/dcfa8f675a2adaea5dad53b32c0c948b47c02f55)** (unsloth), [`q8_0`](https://huggingface.co/unsloth/Magistral-Small-2509-GGUF/blob/77fe877ee8e44eadf97235a1ad77471678eed310/Magistral-Small-2509-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Magistral-Small-2509-GGUF/blob/77fe877ee8e44eadf97235a1ad77471678eed310/Magistral-Small-2509-Q4_K_M.gguf) (unsloth) | `mistral` | compared |
| `mistral-small3.2:24b` | **[`bf16`](https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506/tree/3ed8d341b53ea3d0e4194689905477688a6cf733)** (unsloth), [`q8_0`](https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF/blob/b750ec2299225e492f1bd27cab88a0a595fa848f/Mistral-Small-3.2-24B-Instruct-2506-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF/blob/b750ec2299225e492f1bd27cab88a0a595fa848f/Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf) (unsloth) | `mistral` | compared |
| `mistral-small3.1:24b` | **[`bf16`](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/tree/6422280d08bb8453a133c022ef110d6fdef41559)**, [`q8_0`](https://huggingface.co/unsloth/Mistral-Small-3.1-24B-Instruct-2503-GGUF/blob/d63ca9416f5db4f54a78145fb9a025317a57289f/Mistral-Small-3.1-24B-Instruct-2503-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Mistral-Small-3.1-24B-Instruct-2503-GGUF/blob/d63ca9416f5db4f54a78145fb9a025317a57289f/Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf) (unsloth) | `mistral` | compared |
| `mistral-small:24b` | **[`bf16`](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/tree/8f4e4ef338fcc155464a42e15580e27a3bc91dd9)**, [`q8_0`](https://huggingface.co/unsloth/Mistral-Small-24B-Instruct-2501-GGUF/blob/9a9c399702e1e73a0870a355894aec5e4734a30b/Mistral-Small-24B-Instruct-2501.Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Mistral-Small-24B-Instruct-2501-GGUF/blob/9a9c399702e1e73a0870a355894aec5e4734a30b/Mistral-Small-24B-Instruct-2501-Q4_K_M.gguf) (unsloth) | `mistral` | compared |
| `kimi-linear:48b` | **[`bf16`](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/tree/e1df551a447157d4658b573f9a695d57658590e9)** | `kimi_linear` | compared |
| `moonlight:16b` | **[`bf16`](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct/tree/4e735b07a89f73647dfab71ab91b840f362ede5b)** | `deepseek_v3` | compared |
| `motif2:12.7b` | **[`f32`](https://huggingface.co/Motif-Technologies/Motif-2-12.7B-Instruct/tree/110289b97f7e85311262608a0e454cdc5faf20fa)** | `Motif` | compared |
| `motif:2.6b` | **[`f32`](https://huggingface.co/Motif-Technologies/Motif-2.6B/tree/5b901f07cdecaa3a3f55ad1a1a89ef78bf2beb4d)** | `Motif` | compared |
| `nanbeige4.3:3b` | **[`bf16`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d)**, [`fp8`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-FP8/tree/e50f616464e7c45b0062ecc9810ed7fa111c8b19), [`q4_k_m`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf) | `nanbeige` | compared |
| `nanbeige4.3:33b` | [`bf16`](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/tree/df919e1e2cf077a22204c78b6c826bf3db18bc08), **[`fp8`](https://huggingface.co/Nanbeige/Nanbeige4.3-33B-FP8/tree/0b1acaa19bae10fec482600ada7c9defcb7c4884)** | `llama` | compared |
| `nanbeige4.2:3b` | **[`bf16`](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/tree/b82e54bd609793562a75cbf9337970a93369eab5)**, [`fp8`](https://huggingface.co/Nanbeige/Nanbeige4.2-3B-FP8/tree/e0c88bc0a9a0e3003f91884da33daccffff8e712) | `nanbeige` | compared |
| `nanbeige4.1:3b` | **[`bf16`](https://huggingface.co/Nanbeige/Nanbeige4.1-3B/tree/9c4555c37921c0982af8fffeee1e0a6e6b953c4f)** | `llama` | compared |
| `nanbeige4-thinking:3b` | **[`bf16`](https://huggingface.co/Nanbeige/Nanbeige4-3B-Thinking-2511/tree/396a1fb7a5e1a87941b321b4da85bc510b424d00)** | `llama` | compared |
| `hyperclovax-seed-think:14b` | **[`f32`](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B/tree/9b74e35d4c7e4ffec489f4171273caca8948a2b9)** | `hyperclovax` | compared |
| `hyperclovax-seed-text:1.5b` | **[`bf16`](https://huggingface.co/OpenLLM-Korea/HyperCLOVAX-SEED-Text-Instruct-1.5B/tree/13591b1f42b96a5834639578935f987a8b4bf6d8)** (OpenLLM-Korea) | `llama` | compared |
| `hyperclovax-seed-text:0.5b` | **[`bf16`](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B/tree/3da5046fb0195d14f2497de198136987d35fd644)** | `llama` | compared |
| `nemotron-labs-dory2.0:4b` | **[`bf16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/9707c00c3ead134b9aa301a8ee568b03607e25a3)** | `dory2` | compared |
| `nemotron-labs-dory1.0:4b` | **[`bf16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/tree/ee517dd388a9b348890ae1e00dacc5eb4d0c750d)** | `dory` | compared |
| `nemotron3.5-lightning:30b` | **[`bf16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9)**, [`q8_0`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF/blob/f2d3fe3694501008786e81e5f20360cbf715496a/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf) (unsloth) | `nemotron_h` | compared |
| `nemotron-labs3-puzzle:75b` | [`bf16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-BF16/tree/8fe5546888e9bd03fdbf52d808adebdfca901b52), **[`fp8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-FP8/tree/e437e1e77cfe2bcc4d1a9675de27816c1fa5c9d2)** | `nemotron_h_puzzle` | compared |
| `nemotron3-nano:4b` | **[`bf16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/tree/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f)**, [`fp8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8/tree/3fe6dab75665a93884214ad4b1b95cf02717d081), [`q4_k_m`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF/blob/ba223d14e45525f7fae81db77ea8cabeb2fc6c25/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf) | `nemotron_h` | compared |
| `nemotron3-nano:30b` | [`bf16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/tree/bf77c3174f68ad409e1c2aa60daeb46e32d1c606), **[`fp8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8/tree/9bee19446c0dfd01f356e10979d225b2a6621944)**, [`q4_k_m`](https://huggingface.co/unsloth/Nemotron-3-Nano-30B-A3B-GGUF/blob/9ad8b366c308f931b2a96b9306f0b41aef9cd405/Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf) (unsloth) | `nemotron_h` | compared |
| `nemotron-flash:1b` | **[`bf16`](https://huggingface.co/nvidia/Nemotron-Flash-1B/tree/da87f707f678b5936e67fdcfe598f76ebcc5fdbc)** | `nemotron_flash` | compared |
| `nemotron-nano-v2:9b` | **[`bf16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/tree/6533e8de2c68e4536bf7c411d7a3ce5734111476)**, [`fp8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2-FP8/tree/8bc5eece2eb5514c4bca7f2ec655b91eb554f4c0) | `nemotron_h` | compared |
| `nemotron-flash:3b` | **[`bf16`](https://huggingface.co/nvidia/Nemotron-Flash-3B/tree/e623d13feba1ae694de3ac4ba6224800fb19a56f)** | `nemotron_flash` | compared |
| `gpt-oss:20b` | **[`mxfp4`](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee)** | `gpt_oss` | compared |
| `gpt-oss:120b` | **[`mxfp4`](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a)** | `gpt_oss` | compared |
| `minicpm5:15b` | **[`bf16`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/tree/060a32668a2363f99451509bac436c103e7c5268)**, [`q8_0`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/blob/b88a7997e986940c7c55bb6f584ff73d2322ae66/MiniCPM5-15B-A2.5B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/blob/b88a7997e986940c7c55bb6f584ff73d2322ae66/MiniCPM5-15B-A2.5B-Q4_K_M.gguf) | `minicpm5_moe` | compared |
| `minicpm5:2b` | **[`bf16`](https://huggingface.co/openbmb/MiniCPM5-2B/tree/d51d4c66ed6602a87bb6db31e61f0517e04cac22)**, [`q8_0`](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/blob/8ad02b786ab81e33d465e1c80562640c55ab2877/MiniCPM5-2B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/blob/8ad02b786ab81e33d465e1c80562640c55ab2877/MiniCPM5-2B-Q4_K_M.gguf) | `llama` | compared |
| `minicpm5:1b` | **[`bf16`](https://huggingface.co/openbmb/MiniCPM5-1B/tree/ac83f813ba7da263c51a9f3ec37c2072597e54af)**, [`q8_0`](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF/blob/5385560dd3e232bcc3577fd9442c332cad2facbd/MiniCPM5-1B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF/blob/5385560dd3e232bcc3577fd9442c332cad2facbd/MiniCPM5-1B-Q4_K_M.gguf) | `llama` | compared |
| `minicpm-sala:9.5b` | **[`bf16`](https://huggingface.co/openbmb/MiniCPM-SALA/tree/9180fe1db74f71fb81bc7105efe88f6b19c959b0)** | `minicpm_sala` | compared |
| `minicpm4.1:8b` | **[`bf16`](https://huggingface.co/openbmb/MiniCPM4.1-8B/tree/3a8dfed9c79a45e07dbff95bcd49d792343fa1a3)**, [`q4_k_m`](https://huggingface.co/openbmb/MiniCPM4.1-8B-GGUF/blob/ebb834d0ad9acfa98bd16bc963ec51be5f7e08c1/MiniCPM4.1-8B-Q4_K_M.gguf) | `minicpm` | compared |
| `minicpm4:8b` | **[`bf16`](https://huggingface.co/openbmb/MiniCPM4-8B/tree/bb2ae14cf59d4ca769c4e42ece54cc3b82a58ef7)**, [`q4_k_m`](https://huggingface.co/openbmb/MiniCPM4-8B-GGUF/blob/5e4751f57b110a0318cee65ec82109bad89c12b8/MiniCPM4-8B-Q4_K_M.gguf) | `minicpm` | compared |
| `minicpm4:0.5b` | **[`bf16`](https://huggingface.co/openbmb/MiniCPM4-0.5B/tree/5253c7fcc5e29e1cf3eacb59a58adf1ba4df8630)**, [`q4_0`](https://huggingface.co/openbmb/MiniCPM4-0.5B-QAT-Int4-GGUF/blob/4d70679dbea99c0dfa7bef0c6fa1bffc25997246/MiniCPM4-0.5B-QAT-Int4_gptq_aware_q4_0.gguf) | `minicpm` | compared |
| `olala-v1.0-mini:7b` | **[`bf16`](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/tree/8528ab5107fb64fd5f8e74d57cfa9d8dfa81d1d7)** | `olala` | compared |
| `laguna-xs2.1:33b` | [`bf16`](https://huggingface.co/poolside/Laguna-XS-2.1/tree/c5f36269bbdbd3f27fddc9a9f9dbae0cf2cf57db), **[`fp8`](https://huggingface.co/poolside/Laguna-XS-2.1-FP8/tree/3fd8184a5b76f8788b525c1ac6c820f7314c456e)**, [`q4_k_m`](https://huggingface.co/poolside/Laguna-XS-2.1-GGUF/blob/1a37c0a5fb8c7a18e6106decb6be6327d1b63fa6/Laguna-XS-2.1-Q4_K_M.gguf) | `laguna` | compared |
| `laguna-xs.2:33b` | [`bf16`](https://huggingface.co/poolside/Laguna-XS.2/tree/a397bde04501591d0ac3d74a5d9d0a4ec298ffb8), **[`fp8`](https://huggingface.co/poolside/Laguna-XS.2-FP8/tree/4120e635b8268cef2ef5102b8929cbd0ee6d5ee1)** | `laguna` | compared |
| `plamo3-nict-base:8b` | **[`q8_0`](https://huggingface.co/mmnga-o/plamo-3-nict-8b-base-gguf/blob/e4b163b3a62041244c1e27f842a665fcafece191/plamo-3-nict-8b-base-Q8_0.gguf)** (mmnga-o), [`q4_k_m`](https://huggingface.co/mmnga-o/plamo-3-nict-8b-base-gguf/blob/e4b163b3a62041244c1e27f842a665fcafece191/plamo-3-nict-8b-base-Q4_K_M.gguf) (mmnga-o) | `plamo3` | compared |
| `plamo2.1-cpt:2b` | **[`bf16`](https://huggingface.co/pfnet/plamo-2.1-2b-cpt/tree/07d01cbc359dc2748ac3fd56eb55efd9ef7f3a00)** | `plamo2` | compared |
| `plamo2:1b` | **[`f32`](https://huggingface.co/pfnet/plamo-2-1b/tree/92c75fd6eea9018bcb9c33ee8921589febe071fa)** | `plamo2` | compared |
| `flint-v1.1:40b` | **[`bf16`](https://huggingface.co/RecursiveSI/flint-v1.1/tree/db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469)**, [`q8_0`](https://huggingface.co/unsloth/flint-v1.1-GGUF/blob/3a53d35c54c9cc25c24d535df4d262e10ab04b33/flint-v1.1-Q8_0.gguf) (unsloth) | `flint` | compared |
| `flint:40b` | **[`bf16`](https://huggingface.co/RecursiveSI/flint/tree/2a247be0c0aec895ccb0ac7ca92229ec6df37288)**, [`q8_0`](https://huggingface.co/unsloth/flint-GGUF/blob/20468edfc38ab43d6914cc88b08cbecb05d0fc62/flint-Q8_0.gguf) (unsloth) | `flint` | compared |
| `hrm-text:1b` | **[`bf16`](https://huggingface.co/sapientinc/HRM-Text-1B/tree/22097cbcecdd1301afe30a19a3ee61b96a9863e5)** | `hrm_text` | compared |
| `sarvam:30b` | [`f32`](https://huggingface.co/sarvamai/sarvam-30b/tree/c4565384b0c451d85d6edc1ec799d960210f97b7), **[`fp8`](https://huggingface.co/sarvamai/sarvam-30b-fp8/tree/2539d9c6e243087021bedd20cbfdb6e1a404138e)**, [`q4_k_m`](https://huggingface.co/sarvamai/sarvam-30b-gguf/blob/54e15edbbcb112e7d6c69b612e5041973e953c2f/sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf) | `sarvam_moe` | compared |
| `gigachat4:37b` | [`bf16`](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-bf16/tree/1d0e8225215d3f23b889c3140a1cd0b1ddb52003), **[`fp8`](https://huggingface.co/ai-sage/GigaChat4-37B-A4B/tree/1b4ca599016ae8171b67e288811146219c93eea7)**, [`q4_k_m`](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF/blob/833bd9ec0f37a08bb16f142a915092cc27f8df72/GigaChat4-37B-A4B-Q4_K_M/GigaChat4-37B-A4B-Q4_K_M.gguf) | `gigachat4` | compared |
| `gigachat3.1:10b` | **[`bf16`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-bf16/tree/189fff27a1dee68473960c3d5bca53e0e07a3191)**, **[`fp8`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B/tree/99ef74e635fb6bf2509ff52760818ea10e8f72c8)**, [`q4_k_m`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF/blob/97045b260251cfa86f5ad25638fa2dd074153446/GigaChat3.1-10B-A1.8B-q4_K_M.gguf) | `deepseek_v3` | compared |
| `sage-ncp-preview:9b` | **[`bf16`](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Instruct/tree/f0e1098a4e23dda6a0d7ad326cb4bd994b79cf5a)** | `sage_ncp` | compared |
| `internlm3:8b` | **[`bf16`](https://huggingface.co/internlm/internlm3-8b-instruct/tree/28c99415adaf61767bd1c619f4f99f308fdfd223)**, [`q8_0`](https://huggingface.co/internlm/internlm3-8b-instruct-gguf/blob/da5c6e82dacd20a4914fd304658e17d119b02ed5/internlm3-8b-instruct-q8_0.gguf), [`q4_k_m`](https://huggingface.co/internlm/internlm3-8b-instruct-gguf/blob/da5c6e82dacd20a4914fd304658e17d119b02ed5/internlm3-8b-instruct-q4_k_m.gguf) | `internlm3` | compared |
| `a.x3.1:35b` | **[`bf16`](https://huggingface.co/skt/A.X-3.1/tree/1d994491339bc7087a7735796bb1dda40c2b0826)** | `llama` | compared |
| `a.x3.1-light:7.3b` | **[`bf16`](https://huggingface.co/skt/A.X-3.1-Light/tree/9b41bb2406472634d8812c0b8931fa40fa9a6c3a)** | `llama` | compared |
| `eka1:26b` | **[`bf16`](https://huggingface.co/soketlabs/EKA-1/tree/f343b6eb2a921471ea4af90c1e8946bc6705c7d8)**, [`q8_0`](https://huggingface.co/soketlabs/EKA-1-GGUF/blob/53fb41eee0b5de7aa876c1a9411c730a50166574/EKA-1-Q8_0.gguf) | `eka_v1` | compared |
| `apertus-v1.5:8b` | **[`bf16`](https://huggingface.co/cpral/Apertus-V1.5-8B-ungated/tree/edf1139d1f62a4884604c1333f88e119544bf61a)** (cpral), [`fp8`](https://huggingface.co/onprem-ai/Apertus-v1.5-8B-FP8/tree/e8bd629743737a47b191655cd538cdd7a5a707f1) (onprem-ai), [`q4_k_m`](https://huggingface.co/faruk-zahiragic/Apertus-v1.5-8B-GGUF/blob/8ed96d0d225a8b706229692687b52bd519c4a8e8/apertus-v1.5-8b-Q4_K_M.gguf) (faruk-zahiragic) | `apertus1p5` | compared |
| `apertus-v1.1:1.5b` | **[`bf16`](https://huggingface.co/swiss-ai/Apertus-v1.1-1.5B-Instruct/tree/9e9d01154446a645d30f04174cf1515a38058be7)** | `apertus` | compared |
| `apertus-v1.1:4b` | **[`bf16`](https://huggingface.co/swiss-ai/Apertus-v1.1-4B-Instruct/tree/0d004ae50a03fda815ff7a091a89ab0baec94f3d)** | `apertus` | compared |
| `apertus-v1.1:0.5b` | **[`bf16`](https://huggingface.co/swiss-ai/Apertus-v1.1-0.5B-Instruct/tree/a140fd61fb57422c36a26301caea17edee799874)** | `apertus` | compared |
| `apertus:70b` | **[`bf16`](https://huggingface.co/swiss-ai/Apertus-70B-Instruct-2509/tree/0f2767662a013c0fb631079cea883155252bc3b6)**, [`q8_0`](https://huggingface.co/unsloth/Apertus-70B-Instruct-2509-GGUF/blob/aff98136df0e7c01a23a2e706deb489895b86879/Q8_0/Apertus-70B-Instruct-2509-Q8_0-00001-of-00002.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Apertus-70B-Instruct-2509-GGUF/blob/aff98136df0e7c01a23a2e706deb489895b86879/Apertus-70B-Instruct-2509-Q4_K_M.gguf) (unsloth) | `apertus` | compared |
| `apertus:8b` | **[`bf16`](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509/tree/b946d40447b2b597999b9c86d44bee0b452c919f)**, [`q8_0`](https://huggingface.co/unsloth/Apertus-8B-Instruct-2509-GGUF/blob/61c32783830424ac7a6d0fd80d4166e29dbaee06/Apertus-8B-Instruct-2509-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Apertus-8B-Instruct-2509-GGUF/blob/61c32783830424ac7a6d0fd80d4166e29dbaee06/Apertus-8B-Instruct-2509-Q4_K_M.gguf) (unsloth) | `apertus` | compared |
| `youtu-llm:2b` | **[`bf16`](https://huggingface.co/tencent/Youtu-LLM-2B/tree/d69af0fc88814aafe7528eda55b63283c7790931)** | `youtu` | compared |
| `hunyuan:7b` | **[`bf16`](https://huggingface.co/tencent/Hunyuan-7B-Instruct/tree/6fd6ecb05e76589bc43b79f49e3619445c6b4593)**, [`fp8`](https://huggingface.co/tencent/Hunyuan-7B-Instruct-FP8/tree/812f642094151c8d7ce8812cff98e01c39586172) | `hunyuan_v1_dense` | compared |
| `hunyuan:4b` | **[`bf16`](https://huggingface.co/tencent/Hunyuan-4B-Instruct/tree/167d1128f3f49ab2b644afe494428526309f12cb)**, [`fp8`](https://huggingface.co/tencent/Hunyuan-4B-Instruct-FP8/tree/6a0dc63464084dacf7604af64f66933da8149bad) | `hunyuan_v1_dense` | compared |
| `hunyuan:1.8b` | **[`bf16`](https://huggingface.co/tencent/Hunyuan-1.8B-Instruct/tree/de940610ab5d45b4fedbd37e08444d0dc502837c)**, [`fp8`](https://huggingface.co/tencent/Hunyuan-1.8B-Instruct-FP8/tree/b5ee80f9b3dbb471af578b0573b21359a65933eb) | `hunyuan_v1_dense` | compared |
| `hunyuan:0.5b` | **[`bf16`](https://huggingface.co/tencent/Hunyuan-0.5B-Instruct/tree/2359fb220c010e9d6d62c62d466f0eda179c2cf3)**, [`fp8`](https://huggingface.co/tencent/Hunyuan-0.5B-Instruct-FP8/tree/5735d418a5cea3ba75ac9e92ff22325f9fc3cb80) | `hunyuan_v1_dense` | compared |
| `hunyuan:80b` | [`bf16`](https://huggingface.co/tencent/Hunyuan-A13B-Instruct/tree/290ddb9a56ed23c2c83a1c8081533e58925df952), **[`fp8`](https://huggingface.co/tencent/Hunyuan-A13B-Instruct-FP8/tree/b56026567708b2b41e62c5d595c6f10a51640820)**, [`q4_k_m`](https://huggingface.co/tencent/Hunyuan-A13B-Instruct-GGUF/blob/fab91edee31364882a57e601f4b16f12956a2418/Hunyuan-A13B-Instruct-Q4_K_M.gguf) | `hunyuan_v1_moe` | compared |
| `inkling2-mini:26b` | **[`nvfp4`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c)** | `inkling2_loop` | compared |
| `falcon-h1-tiny:90m` | **[`bf16`](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct/tree/e6389502a0b12cd8da894b395ba5bf7436873b16)**, [`q8_0`](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct-GGUF/blob/578d134817c19bc48991ccff9a14709d664261cc/Falcon-H1-Tiny-90M-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct-GGUF/blob/578d134817c19bc48991ccff9a14709d664261cc/Falcon-H1-Tiny-90M-Instruct-Q4_K_M.gguf) | `falcon_h1` | compared |
| `falcon-h1:7b` | **[`bf16`](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/tree/41e72f27effbab80cd45b6e884688452253a3686)**, [`q8_0`](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct-GGUF/blob/058c8c8f08e57da131ba5f070f9ff1280d141c39/Falcon-H1-7B-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct-GGUF/blob/058c8c8f08e57da131ba5f070f9ff1280d141c39/Falcon-H1-7B-Instruct-Q4_K_M.gguf) | `falcon_h1` | compared |
| `falcon-h1:3b` | **[`bf16`](https://huggingface.co/tiiuae/Falcon-H1-3B-Instruct/tree/01087ec4c132d7f186908716b3530ea187f062a1)**, [`q8_0`](https://huggingface.co/tiiuae/Falcon-H1-3B-Instruct-GGUF/blob/18cc9812739f6040f795ddf9d92c9da9a8551572/Falcon-H1-3B-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/tiiuae/Falcon-H1-3B-Instruct-GGUF/blob/18cc9812739f6040f795ddf9d92c9da9a8551572/Falcon-H1-3B-Instruct-Q4_K_M.gguf) | `falcon_h1` | compared |
| `falcon-h1:34b` | **[`bf16`](https://huggingface.co/tiiuae/Falcon-H1-34B-Instruct/tree/6e6890e26cba1f58b1e6ee70d654ddf054f9fce8)**, [`q8_0`](https://huggingface.co/tiiuae/Falcon-H1-34B-Instruct-GGUF/blob/ceb29e9c241944eb64c44325972c4e9470271d92/Falcon-H1-34B-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/tiiuae/Falcon-H1-34B-Instruct-GGUF/blob/ceb29e9c241944eb64c44325972c4e9470271d92/Falcon-H1-34B-Instruct-Q4_K_M.gguf) | `falcon_h1` | compared |
| `falcon-h1-deep:1.5b` | **[`bf16`](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Deep-Instruct/tree/b6648636ddc906688974282de6e7a243395f5423)**, [`q8_0`](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Deep-Instruct-GGUF/blob/57eee8dc2cd146d663e0031fbd39df97144f03bc/Falcon-H1-1.5B-Deep-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Deep-Instruct-GGUF/blob/57eee8dc2cd146d663e0031fbd39df97144f03bc/Falcon-H1-1.5B-Deep-Instruct-Q4_K_M.gguf) | `falcon_h1` | compared |
| `falcon-h1:1.5b` | **[`bf16`](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Instruct/tree/80ebc50d7799a440b96c93bb6686a3924a09b0cb)**, [`q8_0`](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Instruct-GGUF/blob/0d3a6cfe25fb4eeab0153fb8623aac5b69d6bd0a/Falcon-H1-1.5B-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Instruct-GGUF/blob/0d3a6cfe25fb4eeab0153fb8623aac5b69d6bd0a/Falcon-H1-1.5B-Instruct-Q4_K_M.gguf) | `falcon_h1` | compared |
| `falcon-h1:0.5b` | **[`bf16`](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct/tree/8f2587ca06bff78d8fa1adfccbe8c24d5f86b368)**, [`q8_0`](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct-GGUF/blob/9bf0c2d4391cf4850aa62bfee1d8fe71afba8be2/Falcon-H1-0.5B-Instruct-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct-GGUF/blob/9bf0c2d4391cf4850aa62bfee1d8fe71afba8be2/Falcon-H1-0.5B-Instruct-Q4_K_M.gguf) | `falcon_h1` | compared |
| `falcon-e:3b` | **[`bitnet`](https://huggingface.co/tiiuae/Falcon-E-3B-Instruct/tree/deeb1e557f4eee27f0ebb2389604b8a67c56a74b)** | `llama` | compared |
| `falcon-e:1b` | **[`bitnet`](https://huggingface.co/tiiuae/Falcon-E-1B-Instruct/tree/d20167318084c330b205e221eceed19354197bdc)** | `llama` | compared |
| `gravity-preview:30b` | **[`bf16`](https://huggingface.co/trillionlabs/Gravity-30B-A5B-Preview/tree/4aec2238fef2c7e8adb8bed5f2b7a4198a265163)** | `gravity_moe` | compared |
| `gravity-base:16b` | **[`bf16`](https://huggingface.co/trillionlabs/Gravity-16B-A3B-Base/tree/7b083f1032d524a4703d485741542b2dc2df9963)** | `gravity_moe` | compared |
| `tri-preview:70b` | **[`f32`](https://huggingface.co/trillionlabs/Tri-70B-preview-SFT/tree/c5f36c948d5b4029f98964c424deb4f86136c32c)** | `trillion` | compared |
| `tri:7b` | **[`f32`](https://huggingface.co/trillionlabs/Tri-7B/tree/94e2cc881102428ab9be3df2366a09ac928c2c82)** | `llama` | compared |
| `tri-base:1.9b` | **[`bf16`](https://huggingface.co/trillionlabs/Tri-1.9B-Base/tree/08598ff6e3f2a00bd7fc7cd48eb3aa3d68424e4f)** | `llama` | compared |
| `tri-base:0.5b` | **[`bf16`](https://huggingface.co/trillionlabs/Tri-0.5B-Base/tree/48b5dbae69295173c78089588f0d0e869ea0927e)** | `llama` | compared |
| `villanova2:15b` | **[`bf16`](https://huggingface.co/VillanovaAI/Villanova2-15B-A3B/tree/506434ce573c46b0c881ad8b4b89392866be03ec)**, [`q8_0`](https://huggingface.co/VillanovaAI/Villanova2-15B-A3B-GGUF/blob/4ce1353eac0ebf1600685b197356c7cfd8042a37/Villanova2-15B-A3B-Q8_0.gguf), [`q4_k_m`](https://huggingface.co/VillanovaAI/Villanova2-15B-A3B-GGUF/blob/4ce1353eac0ebf1600685b197356c7cfd8042a37/Villanova2-15B-A3B-Q4_K_M.gguf) | `qwen3_next` | compared |
| `mimo-rl:7b` | **[`bf16`](https://huggingface.co/XiaomiMiMo/MiMo-7B-RL/tree/732bc55e9159c2f11dd049a700af0a3dbf916668)** | `mimo` | compared |
| `aliceai-foundation-base:80b` | **[`bf16`](https://huggingface.co/yandex/AliceAI-Foundation-80B-A3B-Base/tree/6feae06f7971c4e3c739c9630f3d22a058030643)** | `alice_ai` | compared |
| `yandexgpt5-lite:8b` | **[`f16`](https://huggingface.co/yandex/YandexGPT-5-Lite-8B-instruct/tree/b556811768376b46c69caab60c4d1b69df9faaa1)**, [`q4_k_m`](https://huggingface.co/yandex/YandexGPT-5-Lite-8B-instruct-GGUF/blob/9fe287d2f512503046bb008aed350f2b4bbb903d/YandexGPT-5-Lite-8B-instruct-Q4_K_M.gguf) | `llama` | compared |
| `glm4.7-flash:31b` | **[`bf16`](https://huggingface.co/zai-org/GLM-4.7-Flash/tree/7dd20894a642a0aa287e9827cb1a1f7f91386b67)**, [`q8_0`](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/blob/0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/blob/0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q4_K_M.gguf) (unsloth) | `glm4_moe_lite` | compared |
| `glm4:9b` | **[`bf16`](https://huggingface.co/zai-org/GLM-4-9B-0414/tree/645b8482494e31b6b752272bf7f7f273ef0f3caf)**, [`q8_0`](https://huggingface.co/unsloth/GLM-4-9B-0414-GGUF/blob/40a17a0c8f24664ddd851dafd03935553c25a57e/GLM-4-9B-0414-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/GLM-4-9B-0414-GGUF/blob/40a17a0c8f24664ddd851dafd03935553c25a57e/GLM-4-9B-0414-Q4_K_M.gguf) (unsloth) | `glm4` | compared |
| `glm4:32b` | **[`bf16`](https://huggingface.co/zai-org/GLM-4-32B-0414/tree/077b5c2f5c43bd3239fd605a0600229e8facbd4a)**, [`q8_0`](https://huggingface.co/unsloth/GLM-4-32B-0414-GGUF/blob/13abb7e80567c1c28bbea7f04eb386b7bf10f99b/GLM-4-32B-0414-Q8_0.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/GLM-4-32B-0414-GGUF/blob/13abb7e80567c1c28bbea7f04eb386b7bf10f99b/GLM-4-32B-0414-Q4_K_M.gguf) (unsloth) | `glm4` | compared |
| `zaya1-preview:74b` | **[`bf16`](https://huggingface.co/Zyphra/ZAYA1-74B-preview/tree/bc8eb46689f826a195f25878093b6737568a6bc0)** | `zaya` | compared |
| `zaya1:8b` | **[`bf16`](https://huggingface.co/Zyphra/ZAYA1-8B/tree/67d34da515b30409ee8daa67c3605c4402d03f6f)** | `zaya` | compared |
| `qwen3.8:2.4t` | [`bf16`](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/tree/4f885e51d6bbfee5866446d56d3f96f336c39723), [`fp8`](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8/tree/20eb193648df645e73f4572dbf53df50cb4d9fdd) | `qwen3_5_moe` | untested |
| `qwen3.5:122b` | [`bf16`](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/tree/dc4d348443bc740c68e2d77492492c11606384d5), [`fp8`](https://huggingface.co/Qwen/Qwen3.5-122B-A10B-FP8/tree/a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9), [`q4_k_m`](https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF/blob/51eab4d59d53f573fb9206cb3ce613f1d0aa392b/Q4_K_M/Qwen3.5-122B-A10B-Q4_K_M-00001-of-00003.gguf) (unsloth) | `qwen3_5_moe` | untested |
| `qwen3.5:397b` | [`bf16`](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/tree/8472618112abcbd45acbcdc58436aff4233c23f7), [`fp8`](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/tree/ea5b4f81096f3901c91dea97f81324302495781d), [`q4_k_m`](https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF/blob/da33c16fa4440f831149fcf53b98a22bc07785e5/Q4_K_M/Qwen3.5-397B-A17B-Q4_K_M-00001-of-00006.gguf) (unsloth) | `qwen3_5_moe` | untested |
| `qwen3-coder:480b` | [`bf16`](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct/tree/9d90cf8fca1bf7b7acca42d3fc9ae694a2194069), [`fp8`](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8/tree/003f183a92fbe5b9a8325aaa8b2ae797c91dd90f), [`q4_k_m`](https://huggingface.co/unsloth/Qwen3-Coder-480B-A35B-Instruct-GGUF/blob/b86deeefd82f1a3374c5536dfc1dd0ce27ac092d/Q4_K_M/Qwen3-Coder-480B-A35B-Instruct-Q4_K_M-00001-of-00006.gguf) (unsloth) | `qwen3_moe` | untested |
| `qwen3:235b` | [`bf16`](https://huggingface.co/Qwen/Qwen3-235B-A22B/tree/8efa61729e24bd65b1d152b5ab5409052aa80e65), [`fp8`](https://huggingface.co/Qwen/Qwen3-235B-A22B-FP8/tree/39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35), [`q4_k_m`](https://huggingface.co/Qwen/Qwen3-235B-A22B-GGUF/blob/211e807ecd6d37446a747409108783e39a04e80f/Q4_K_M/Qwen3-235B-A22B-Q4_K_M-00001-of-00005.gguf) | `qwen3_moe` | untested |
| `ring-flash-linear2.0:104b` | [`bf16`](https://huggingface.co/inclusionAI/Ring-flash-linear-2.0/tree/82b35417df6d649da5948dadad67fce0769b40f2) | `bailing_moe_linear` | untested |
| `ling-flash2.0:103b` | [`bf16`](https://huggingface.co/inclusionAI/Ling-flash-2.0/tree/96f9b7a73e531b0ca05f8839ea9f271948ad8ea4) | `bailing_moe` | untested |
| `ling-plus:293b` | [`bf16`](https://huggingface.co/inclusionAI/Ling-plus/tree/a31ce668a94c64d9bff94c456f42a1c7acd39e43) | `bailing_moe` | untested |
| `trinity-large-thinking:399b` | [`bf16`](https://huggingface.co/arcee-ai/Trinity-Large-Thinking/tree/6d0ca02131d134c9a94d8964ed57b6d088e9e655), [`q8_0`](https://huggingface.co/arcee-ai/Trinity-Large-Thinking-GGUF/blob/352ed5f50f0148466e596950c29aecb51bed4cb3/Trinity-Large-Thinking-Q8_0/Trinity-Large-Thinking-Q8_0-00001-of-00011.gguf), [`q4_k_m`](https://huggingface.co/arcee-ai/Trinity-Large-Thinking-GGUF/blob/352ed5f50f0148466e596950c29aecb51bed4cb3/Trinity-Large-Thinking-Q4_K_M/Trinity-Large-Thinking-Q4_K_M-00001-of-00007.gguf) | `afmoe` | untested |
| `ernie4.5:300b` | [`bf16`](https://huggingface.co/baidu/ERNIE-4.5-300B-A47B-PT/tree/47bbaf1c9e356313c3cb2ded9078a494fb152f0e), [`q8_0`](https://huggingface.co/unsloth/ERNIE-4.5-300B-A47B-PT-GGUF/blob/d09b64f89a96e3896ca84df7184c98a74604c04d/Q8_0/ERNIE-4.5-300B-A47B-PT-Q8_0-00001-of-00007.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/ERNIE-4.5-300B-A47B-PT-GGUF/blob/d09b64f89a96e3896ca84df7184c98a74604c04d/Q4_K_M/ERNIE-4.5-300B-A47B-PT-Q4_K_M-00001-of-00004.gguf) (unsloth) | `ernie4_5_moe` | untested |
| `deepseek-v3.1:684b` | [`fp8`](https://huggingface.co/deepseek-ai/DeepSeek-V3.1/tree/c0781d039fb7a1ba2abc4add0bdc293e92d2b8db), [`q4_k_m`](https://huggingface.co/unsloth/DeepSeek-V3.1-GGUF/blob/feb73effeee56ec0e5733a38c825d8fec1d76314/Q4_K_M/DeepSeek-V3.1-Q4_K_M-00001-of-00009.gguf) (unsloth) | `deepseek_v3` | untested |
| `deepseek-v3:684b` | [`fp8`](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324/tree/e9b33add76883f293d6bf61f6bd89b497e80e335), [`q4_k_m`](https://huggingface.co/unsloth/DeepSeek-V3-0324-GGUF/blob/522a005de381512eeb3e22aff4232335431f7303/Q4_K_M/DeepSeek-V3-0324-Q4_K_M-00001-of-00009.gguf) (unsloth) | `deepseek_v3` | untested |
| `deepseek-r1:684b` | [`fp8`](https://huggingface.co/deepseek-ai/DeepSeek-R1/tree/56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad), [`q4_k_m`](https://huggingface.co/unsloth/DeepSeek-R1-GGUF/blob/4dab99fdb3fea560e5a402b49c6ef11e025321a8/DeepSeek-R1-Q4_K_M/DeepSeek-R1-Q4_K_M-00001-of-00009.gguf) (unsloth) | `deepseek_v3` | untested |
| `gemma3:27b` | [`bf16`](https://huggingface.co/unsloth/gemma-3-27b-it/tree/7a5a3053dbd5d1d58e48159e87b9df2fc545a49a) (unsloth), [`q8_0`](https://huggingface.co/unsloth/gemma-3-27b-it-GGUF/blob/7cd0121f2530b00e42c4df952d4cad4418c0b3c1/gemma-3-27b-it-Q8_0.gguf) (unsloth), [`q4_0`](https://huggingface.co/unsloth/gemma-3-27b-it-qat-GGUF/blob/4b6575bdc9244e8c618f3687a06619b63afcbb5c/gemma-3-27b-it-qat-Q4_0.gguf) (unsloth) | `gemma3` | untested |
| `k2-v2:73b` |  | `llama` | untested |
| `mistral-medium3.5:128b` | [`fp8`](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B/tree/ff62230e1c990bdf05bbf6efa1c73fefe094ebf4), [`q4_k_m`](https://huggingface.co/unsloth/Mistral-Medium-3.5-128B-GGUF/blob/c8f5b1477e1b22cd2d819157d450f001f7047298/Q4_K_M/Mistral-Medium-3.5-128B-Q4_K_M-00001-of-00003.gguf) (unsloth) | `ministral3` | untested |
| `devstral2:123b` | [`fp8`](https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512/tree/9e1ea36ef022e0eeee598f0edbd27a54b8e09334), [`q4_k_m`](https://huggingface.co/unsloth/Devstral-2-123B-Instruct-2512-GGUF/blob/1f2bfbe35f7f9071d9b318374bf5eeffefab4459/Q4_K_M/Devstral-2-123B-Instruct-2512-Q4_K_M-00001-of-00002.gguf) (unsloth) | `ministral3` | untested |
| `nemotron3-ultra:550b` | [`bf16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498), [`q8_0`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Ultra-550B-A55B-GGUF/blob/2fb7d5b3f4eae7aedb18b4839b6a6300111e46f6/Q8_0/NVIDIA-Nemotron-3-Ultra-550B-A55B-Q8_0-00001-of-00014.gguf) (unsloth) | `nemotron_h` | untested |
| `nemotron3-super:120b` | [`bf16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/tree/2dc98e2afe4face0e4ce40972a915c45368bd34a), [`fp8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8/tree/744b1880a37996c5d56bf454ae164dfd74d77c4e) | `nemotron_h` | untested |
| `laguna-s2.1:118b` | [`bf16`](https://huggingface.co/poolside/Laguna-S-2.1/tree/0f573140834b11cfac0c2af97a101a7a69a13e22), [`fp8`](https://huggingface.co/poolside/Laguna-S-2.1-FP8/tree/06d71e91db70a11b08ee6a09c3c4818c85a61953), [`q4_k_m`](https://huggingface.co/poolside/Laguna-S-2.1-GGUF/blob/19036076775e9ba6758595f78af99cb976ef8ff0/laguna-s-2.1-Q4_K_M.gguf) | `laguna` | untested |
| `laguna-m.1:226b` | [`bf16`](https://huggingface.co/poolside/Laguna-M.1/tree/2bf8a4ab6d2e8e1e0d92a41318532a0fee1640d6), [`fp8`](https://huggingface.co/poolside/Laguna-M.1-FP8/tree/3732a656e6f0bf09f90250518d8de9c8e5c54f12) | `laguna` | untested |
| `gigachat4:708b` | [`bf16`](https://huggingface.co/ai-sage/GigaChat4-708B-A41B-bf16/tree/886d5f3827f3858155af5663bac10fa58417e5a7), [`fp8`](https://huggingface.co/ai-sage/GigaChat4-708B-A41B/tree/4606462222c96128c055763cebb5285a99c8f0e2), [`q4_k_m`](https://huggingface.co/ai-sage/GigaChat4-708B-A41B-GGUF/blob/e2b2e0dffd6a9dfe5a0c012441bb64f91eb0b650/GigaChat4-708B-A41B-Q4_K_M/GigaChat4-708B-A41B-Q4_K_M-00001-of-00009.gguf) | `gigachat4` | untested |
| `gigachat3.1:702b` | [`bf16`](https://huggingface.co/ai-sage/GigaChat3.1-702B-A36B-bf16/tree/39c64e29a521c9feb29001d9134f551d160e0820), [`fp8`](https://huggingface.co/ai-sage/GigaChat3.1-702B-A36B/tree/50bb0c401d86395c45e0ac79bb1f3d751eadefa6), [`q4_k_m`](https://huggingface.co/ai-sage/GigaChat3.1-702B-A36B-GGUF/blob/da1ffd776aa84fb1422feba51dbbe8795bf857cd/GigaChat3.1-702B-A36B-q4_K_M/GigaChat3.1-702B-A36B-q4_K_M-00001-of-00009.gguf) | `deepseek_v3` | untested |
| `apertus-v1.5:70b` | [`bf16`](https://huggingface.co/cpral/Apertus-V1.5-70B-ungated/tree/69b7e9278266a1b24271901be00d99b28e38db6a) (cpral), [`fp8`](https://huggingface.co/onprem-ai/Apertus-v1.5-70B-FP8/tree/70378c8df951c9f932e0a28f72e0148d868b5f6b) (onprem-ai) | `apertus1p5` | untested |
| `tri:21b` | [`f16`](https://huggingface.co/KnutJaegersberg/Tri-21B-fp16/tree/d86bbb35e6125c787299e0bc1e256d3c82076517) (KnutJaegersberg) | `trillion` | untested |

## Refused because of a setting

`llm` has code for the type, but does not know these settings:

| Model | Versions | Type | Settings |
|---|---|---|---|
| `ling3.3-flash:564b` | [`fp8`](https://huggingface.co/inclusionAI/Ling-3.3-flash/tree/074dfaeb977591ddd9a86e813f3426e76ac070cc) | `bailing_hybrid` | `norm_query_embeds` |
| `ling3.2-flash:573b` | [`fp8`](https://huggingface.co/inclusionAI/Ling-3.2-flash/tree/33f3d5c19da71059753421f9381e88b49366343d) | `bailing_hybrid` | `norm_query_embeds` |
| `ling3.2-air:128b` | [`fp8`](https://huggingface.co/inclusionAI/Ling-3.2-air/tree/34edbe8dc354353e72129718c469d2caa268f3f2) | `bailing_hybrid` | `max_position_embeddings`, `norm_query_embeds`, `rope_scaling` |
| `ling3.1-flash:572b` | [`fp8`](https://huggingface.co/inclusionAI/Ling-3.1-flash/tree/c252f7838ab7192c982ec503f3a32b32bad0bd1f) | `bailing_hybrid` | `num_nextn_predict_layers` |
| `ling3.0-flash:127b` | [`bf16`](https://huggingface.co/inclusionAI/Ling-3.0-flash/tree/fcc60a52b34c69c6271d0ac8a8cb0815020b6a43), [`fp8`](https://huggingface.co/inclusionAI/Ling-3.0-flash-fp8/tree/88d48c5a46e1b2f609144e83d95b8ac47528b12e), [`q4_k_m`](https://huggingface.co/inclusionAI/Ling-3.0-flash-GGUF/blob/29edce5130491e638f3e5ebec91fa0a5ed4f780e/Q4_K_M/Ling-3.0-flash-Q4_K_M-00001-of-00002.gguf) | `bailing_hybrid` | `num_nextn_predict_layers` |
| `ling2.6:1t` | [`fp8`](https://huggingface.co/inclusionAI/Ling-2.6-1T/tree/653026b0ba07b69ff81e03ef2e44eddd8b493cf5) | `bailing_hybrid` | `short_conv_kernel_size` |
| `ling2.6-flash:107b` | [`bf16`](https://huggingface.co/inclusionAI/Ling-2.6-flash/tree/89f8441a870241ea8c36959b629393045d565e0e), [`fp8`](https://huggingface.co/inclusionAI/Ling-2.6-flash-fp8/tree/8bc416b60fe28be33303d57bb77dd826445a1eb1) | `bailing_hybrid` | `short_conv_kernel_size` |
| `ling2.5:1t` | [`bf16`](https://huggingface.co/inclusionAI/Ling-2.5-1T/tree/9c9d569b9183743eadee7f5ff13c15526fd0c751) | `bailing_hybrid` | `short_conv_kernel_size` |
| `ling:1t` | [`bf16`](https://huggingface.co/inclusionAI/Ling-1T/tree/9fd8c406bbd60bdad34dcd8be6af6f1896d7e8da), [`q8_0`](https://huggingface.co/unsloth/Ling-1T-GGUF/blob/dfd0505d271ddf411a42474f1045cd36f1b8dc1f/Q8_0/Ling-1T-Q8_0-00001-of-00023.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/Ling-1T-GGUF/blob/dfd0505d271ddf411a42474f1045cd36f1b8dc1f/Q4_K_M/Ling-1T-Q4_K_M-00001-of-00013.gguf) (unsloth) | `bailing_moe` | `rotary_dim`, `using_split_qkv_in_self_attention` |
| `command-a-plus:219b` | [`bf16`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/tree/5fb6fde5fd12ff89356aae552e11883bc49f069b), [`fp8`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-fp8/tree/b2773839a95560b2bf0443865b118d6debe2d1b5) | `cohere2_moe` | `adapter_layer_norm_eps`, `alignment_activation_fn`, `alignment_intermediate_size`, `downsample_factor`, `enable_adapter_layer_norm`, `image_token`, `max_splits_per_img`, `vision_feature_select_strategy` |
| `c4ai-command-a:111b` | [`bf16`](https://huggingface.co/unsloth/c4ai-command-a-03-2025/tree/26b8ba0749d8c9424ad8f9ab45b5e99356d587ac) (unsloth), [`q8_0`](https://huggingface.co/unsloth/c4ai-command-a-03-2025-GGUF/blob/5ca94ecdf2f60896faaf110a93902bcb1eaefd22/Q8_0/c4ai-command-a-03-2025-Q8_0-00001-of-00003.gguf) (unsloth), [`q4_k_m`](https://huggingface.co/unsloth/c4ai-command-a-03-2025-GGUF/blob/5ca94ecdf2f60896faaf110a93902bcb1eaefd22/Q4_K_M/c4ai-command-a-03-2025-Q4_K_M-00001-of-00002.gguf) (unsloth) | `cohere2` | `use_parallel_embedding` |
| `openpangu-embedded-v1.1:7b` | [`bf16`](https://huggingface.co/openpangu/openPangu-Embedded-7B-V1.1/tree/fc8600e96bf5d81467f7d19210dca41b377560da) | `PanguEmbedded` | `rope_theta` |
| `k2-horizon:375b` | [`bf16`](https://huggingface.co/IFM/K2-Horizon-375B-A23B/tree/4e365bf667895ab23ed4a052b63c0a4fde474bef), [`fp8`](https://huggingface.co/IFM/K2-Horizon-375B-A23B-FP8/tree/22ce13112e2020facf758fbaa3dcf81b4272eef2) | `k2_horizon` | `rope_head_dim` |
| `mellum-base:4b` | **[`bf16`](https://huggingface.co/JetBrains/Mellum-4b-base/tree/83cce2605fbdf6a3868627e9b0a5924e0072b94d)**, [`q8_0`](https://huggingface.co/JetBrains/Mellum-4b-base-gguf/blob/7000183cb129702bb2b66485c11f6141771dd6a8/mellum-4b-base.Q8_0.gguf) | `llama` | `max_sequence_length` |
| `nemochonk-flash-preview:422b` | [`mxfp4`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29) | `mistral_large5` | `lower_bound` |
| `kimi-k3.1-pro:2.8t` | [`mxfp4`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/c51ef0766d2cef8b78c972f97710245f9866c939) | `kimi_linear` | `activation_situ_beta`, `attn_res_block_size`, `dsa_config`, `gate_lower_bound`, `hidden_act`, `latent_moe_use_norm`, `mla_use_output_gate`, `routed_expert_hidden_size` |
| `kimi-k3:2.8t` | [`mxfp4`](https://huggingface.co/moonshotai/Kimi-K3/tree/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b) | `kimi_linear` | `activation_situ_beta`, `attn_res_block_size`, `gate_lower_bound`, `hidden_act`, `latent_moe_use_norm`, `mla_use_output_gate`, `routed_expert_hidden_size` |
| `motif3:315b` | [`bf16`](https://huggingface.co/Motif-Technologies/Motif-3/tree/2ed2ed5cfabffa10fdabb2fc0d0288f8e6de893a) | `Motif` | `use_sliding_window` |
| `hyperclovax-seed-think:32b` | [`bf16`](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-32B/tree/3c2b6338613c4e5ede30788d868363125a262934) | `hyperclovax` | `anyres`, `audio_projector_type`, `hidden_size`, `ignore_index`, `max_num_grids`, `num_queries_vis_abstractor`, `possible_resolutions`, `proj_pos_emb`, `proj_prenorm`, `unpad`, `use_1x1_grid`, `vision_projector_type` |

## Types without code

There are 49. These are used by at least four models:

| Type | Models | |
|---|---|---|
| `glm4_moe` | 4 | `glm4.7:358b`, `glm4.6:357b`, `glm4.5-air:110b`, `glm4.5:358b` |
| `glm_moe_dsa` | 4 | `glm5.3:753b`, `glm5.2:753b`, `glm5.1:754b`, `glm5:754b` |
| `kimi_k2` | 4 | `kimi-k2.7-code:1t`, `kimi-k2.6:1t`, `kimi-k2.5:1t`, `kimi-k2:1t` |
| `mimo_v2` | 4 | `mimo-v2.6-pro-rl:1t`, `mimo-v2.6-flash-rl:311b`, `mimo-v2.5-pro:1t`, `mimo-v2.5:311b` |
| `minimax_m2` | 4 | `minimax-m2.7:229b`, `minimax-m2.5:229b`, `minimax-m2.1:229b`, `minimax-m2:229b` |

## Publishers

| Publisher | Models | Newest | Added |
|---|---|---|---|
| [Ai2](ai2.yaml) | 13 | `olmo-research-preview-base:72b` | 2026-12-15 |
| [AI21](ai21.yaml) | 5 | `ai21-jamba2-mini:52b` | 2026-01-06 |
| [Aleph Alpha](aleph_alpha.yaml) | 3 | `bienenelfe-mini:12b` | 2026-11-24 |
| [Alibaba](alibaba.yaml) | 27 | `qwen4:35b` | 2026-12-03 |
| [Amazon](amazon.yaml) | 1 | `ergo:1.1t` | 2026-11-23 |
| [Ant Group](ant_group.yaml) | 17 | `ling3.3-flash:564b` | 2026-12-24 |
| [Arcee](arcee.yaml) | 4 | `trinity-large-thinking:399b` | 2026-04-01 |
| [Baidu](baidu.yaml) | 4 | `ernie5.5-flash-preview:300b` | 2026-11-23 |
| [BharatGen](bharatgen.yaml) | 4 | `param2-thinking:17b` | 2026-02-16 |
| [ByteDance](bytedance.yaml) | 3 | `seed-oss:36b` | 2025-08-20 |
| [China Telecom](china_telecom.yaml) | 5 | `xing4.1-preview:287b` | 2026-11-25 |
| [Cohere](cohere.yaml) | 4 | `north-mini-code1.0:30b` | 2026-06-05 |
| [DeepSeek](deepseek.yaml) | 7 | `deepseek-v4.1-flash:763b` | 2026-09-10 |
| [Google](google.yaml) | 13 | `gemma4:12b` | 2026-05-23 |
| [Huawei](huawei.yaml) | 6 | `openpangu2.0-pro:541b` | 2026-07-30 |
| [Hugging Face](hugging_face.yaml) | 1 | `smollm3:3b` | 2025-07-08 |
| [IBM](ibm.yaml) | 20 | `granite4.2:8b` | 2026-08-07 |
| [iFlytek](iflytek.yaml) | 4 | `spark-x2.6:4b` | 2026-10-19 |
| [IFM](ifm.yaml) | 7 | `k2-horizon-mova:36b` | 2026-09-01 |
| [JD](jd.yaml) | 1 | `joyai-llm-flash:49b` | 2026-02-14 |
| [JetBrains](jetbrains.yaml) | 3 | `mellum2.1:12b` | 2026-11-13 |
| [Kakao](kakao.yaml) | 6 | `kanana2:3b` | 2026-07-24 |
| [KRAFTON](krafton.yaml) | 2 | `raon1-mini:29b` | 2026-11-24 |
| [LG](lg.yaml) | 8 | `k-exaone2.0:750b` | 2026-07-29 |
| [Liquid AI](liquid_ai.yaml) | 13 | `lfm3:1.7b` | 2026-10-23 |
| [LLM-jp](llm_jp.yaml) | 1 | `llm-jp4.2-thinking:8b` | 2026-12-22 |
| [Meituan](meituan.yaml) | 1 | `longcat2.5:1.8t` | 2026-11-04 |
| [Meta](meta.yaml) | 5 | `muse-glimmer1.5:30b` | 2026-12-10 |
| [Microsoft](microsoft.yaml) | 7 | `aion1.0:2.3b` | 2026-11-18 |
| [MiniMax](minimax.yaml) | 8 | `minimax-m3.1-flash:220b` | 2026-10-17 |
| [Mistral](mistral.yaml) | 15 | `nemochonk-nano-preview:95b` | 2026-12-16 |
| [Moonshot](moonshot.yaml) | 8 | `kimi-k3.1-pro:2.8t` | 2026-11-02 |
| [Motif](motif.yaml) | 3 | `motif3:315b` | 2026-08-07 |
| [Nanbeige](nanbeige.yaml) | 5 | `nanbeige4.3:3b` | 2026-12-08 |
| [Naver](naver.yaml) | 4 | `hyperclovax-seed-think:32b` | 2025-12-23 |
| [Nex AGI](nex_agi.yaml) | 1 | `nex-n3-base:266b` | 2026-12-06 |
| [NVIDIA](nvidia.yaml) | 11 | `nemotron-labs-dory2.0:4b` | 2026-12-20 |
| [OpenAI](openai.yaml) | 2 | `gpt-oss:20b` | 2025-08-04 |
| [OpenBMB](openbmb.yaml) | 7 | `minicpm5:15b` | 2026-11-18 |
| [OVHcloud](ovhcloud.yaml) | 1 | `olala-v1.0-mini:7b` | 2026-10-30 |
| [Poolside](poolside.yaml) | 4 | `laguna-s2.1:118b` | 2026-07-13 |
| [Preferred Networks](preferred_networks.yaml) | 7 | `plamo3-nict-base:8b` | 2025-10-24 |
| [Recursive](recursive.yaml) | 2 | `flint-v1.1:40b` | 2026-12-02 |
| [Reflection](reflection.yaml) | 1 | `beam1.0:501b` | 2026-10-07 |
| [Sapient Intelligence](sapient.yaml) | 1 | `hrm-text:1b` | 2026-05-17 |
| [Sarvam](sarvam.yaml) | 2 | `sarvam:30b` | 2026-03-03 |
| [Sber](sber.yaml) | 5 | `gigachat4:708b` | 2026-11-20 |
| [Shanghai AI Lab](shanghai_ai_lab.yaml) | 2 | `sage-ncp-preview:9b` | 2026-12-23 |
| [SK Telecom](sk_telecom.yaml) | 4 | `a.x-k2:692b` | 2026-07-28 |
| [Soket](soket.yaml) | 1 | `eka1:26b` | 2026-11-30 |
| [StepFun](stepfun.yaml) | 4 | `step5-preview:604b` | 2026-09-20 |
| [Swiss AI](swiss_ai.yaml) | 7 | `apertus-v1.5:8b` | 2026-07-24 |
| [Tencent](tencent.yaml) | 10 | `hy4.1-flash:220b` | 2026-12-22 |
| [Thinking Machines](thinking_machines.yaml) | 4 | `inkling2-mini:26b` | 2026-11-17 |
| [TII](tii.yaml) | 9 | `falcon-h1-tiny:90m` | 2026-01-12 |
| [Trillion Labs](trillion_labs.yaml) | 7 | `gravity-preview:30b` | 2026-09-09 |
| [Upstage](upstage.yaml) | 2 | `solar-open2:250b` | 2026-07-22 |
| [Villanova.AI](villanova.yaml) | 1 | `villanova2:15b` | 2026-11-05 |
| [Xiaohongshu](xiaohongshu.yaml) | 2 | `dots3-note-prev:288b` | 2026-08-09 |
| [Xiaomi](xiaomi.yaml) | 6 | `mimo-v2.6-pro-rl:1t` | 2026-09-21 |
| [Yandex](yandex.yaml) | 2 | `aliceai-foundation-base:80b` | 2026-09-12 |
| [Z.ai](zai.yaml) | 13 | `glm5.4:754b` | 2026-12-01 |
| [Zyphra](zyphra.yaml) | 2 | `zaya1-preview:74b` | 2026-05-05 |
