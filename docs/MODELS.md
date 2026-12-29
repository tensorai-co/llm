# Models

Published models that were compared with Transformers.

A text goes through the model: three quarters at once, and the rest
one token at a time, while a second sequence joins in the same steps. The tables
show how often the most likely next token is the same as in Transformers with
`F32`, and how far the scores are apart on average.

On an NVIDIA RTX A6000, with 795 or 874 tokens:

| Model | Type | Same best token | Average error |
|---|---|---|---|
| Qwen3.8-27B, FP8 | `F32` | 1,310 of 1,310 | 0.00004 |
| | `BF16` | 1,300 of 1,310 (99%) | 0.094 |
| | `BF16`, in Transformers itself | 865 of 874 (99%) | 0.089 |
| Qwen3.6-27B, FP8 | `F32` | 1,310 of 1,310 | 0.00005 |
| | `BF16` | 1,300 of 1,310 (99%) | 0.183 |
| | `BF16`, in Transformers itself | 865 of 874 (99%) | 0.165 |
| Qwen3.5-9B | `F32` | 1,310 of 1,310 | 0.00001 |
| | `BF16` | 1,303 of 1,310 (99%) | 0.039 |
| | `BF16`, in Transformers itself | 871 of 874 (100%) | 0.050 |
| Qwen3.5-4B | `F32` | 1,310 of 1,310 | 0.00001 |
| | `BF16` | 1,301 of 1,310 (99%) | 0.046 |
| | `BF16`, in Transformers itself | 866 of 874 (99%) | 0.044 |
| Qwen3.5-2B | `F32` | 1,310 of 1,310 | 0.00001 |
| | `BF16` | 1,304 of 1,310 (100%) | 0.028 |
| | `BF16`, in Transformers itself | 867 of 874 (99%) | 0.030 |
| Qwen3.5-0.8B | `F32` | 1,310 of 1,310 | 0.00000 |
| | `BF16` | 1,297 of 1,310 (99%) | 0.032 |
| | `BF16`, in Transformers itself | 864 of 874 (99%) | 0.036 |
| Qwen3.6-35B-A3B, FP8 | `F32` | 1,310 of 1,310 | 0.00001 |
| | `BF16` | 1,283 of 1,310 (98%) | 0.235 |
| | `BF16`, in Transformers itself | 859 of 874 (98%) | 0.224 |
| Qwen3-14B, FP8 | `F32` | 1,191 of 1,191 | 0.00002 |
| | `BF16` | 1,182 of 1,191 (99%) | 0.063 |
| | `BF16`, in Transformers itself | 789 of 795 (99%) | 0.100 |
| Qwen3-8B | `F32` | 1,191 of 1,191 | 0.00006 |
| | `BF16` | 1,181 of 1,191 (99%) | 0.154 |
| | `BF16`, in Transformers itself | 789 of 795 (99%) | 0.110 |
| Qwen3-4B | `F32` | 1,191 of 1,191 | 0.00002 |
| | `BF16` | 1,176 of 1,191 (99%) | 0.090 |
| | `BF16`, in Transformers itself | 783 of 795 (98%) | 0.106 |
| Qwen3-1.7B | `F32` | 1,191 of 1,191 | 0.00002 |
| | `BF16` | 1,172 of 1,191 (98%) | 0.074 |
| | `BF16`, in Transformers itself | 782 of 795 (98%) | 0.111 |
| Qwen2.5-1.5B-Instruct | `F32` | 1,191 of 1,191 | 0.00001 |
| | `BF16` | 1,175 of 1,191 (99%) | 0.062 |
| | `BF16`, in Transformers itself | 758 of 795 (95%) | 0.433 |

On an NVIDIA L40S, with about 355 tokens:

| Model | Type | Same best token | Average error |
|---|---|---|---|
| gpt-oss-20b, MXFP4 | `F32` | 525 of 525 | 0.00000 |
| | `BF16` | 506 of 525 (96%) | 0.111 |
| | `BF16`, in Transformers itself | 339 of 351 (97%) | 0.130 |
| DeepSeek-R1-Distill-Llama-8B | `F32` | 529 of 529 | 0.00001 |
| | `BF16` | 523 of 529 (99%) | 0.033 |
| | `BF16`, in Transformers itself | 348 of 353 (99%) | 0.036 |
| SmolLM2-1.7B-Instruct | `F32` | 537 of 537 | 0.00001 |
| | `BF16` | 524 of 537 (98%) | 0.159 |
| | `BF16`, in Transformers itself | 349 of 359 (97%) | 0.166 |
| Qwen3-0.6B | `F32` | 531 of 531 | 0.00001 |
| | `BF16` | 511 of 531 (96%) | 0.047 |
| | `BF16`, in Transformers itself | 339 to 345 of 355 (95 to 97%) | 0.062 |
| Qwen3-30B-A3B, FP8 | `F32` | 531 of 531 | 0.00000 |
| | `BF16` | 511 of 531 (96%) | 0.165 |
| | `BF16`, in Transformers itself | 339 of 355 (95%) | 0.194 |

`BF16` rounds more than `F32`, so it cannot match exactly, here or in
Transformers. The two are about equally close. The range for Qwen3-0.6B comes from
two versions of attention that Transformers has.

FP8 and MXFP4 weights stay that small on the GPU in both types. The type is what
the model calculates in.

## Which files

These exact versions were tested:

| Model | `model_type` | Version |
|---|---|---|
| [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | `gpt_oss` | [`6cee5e8`](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) |
| [deepseek-ai/DeepSeek-R1-Distill-Llama-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B) | `llama` | [`6a6f4aa`](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/tree/6a6f4aa4197940add57724a7707d069478df56b1) |
| [HuggingFaceTB/SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | `llama` | [`31b70e2`](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) |
| [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | `qwen3_5` | [`c3a462c`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81) |
| [Qwen/Qwen3.6-27B-FP8](https://huggingface.co/Qwen/Qwen3.6-27B-FP8) | `qwen3_5` | [`a56219b`](https://huggingface.co/Qwen/Qwen3.6-27B-FP8/tree/a56219b8202864dc6d3e565be5ff1eea01f54cb4) |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | `qwen3_5` | [`c202236`](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `qwen3_5` | [`851bf6e`](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | `qwen3_5` | [`15852e8`](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) |
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | `qwen3_5` | [`2fc0636`](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) |
| [Qwen/Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) | `qwen3_5_moe` | [`c653bba`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/tree/c653bba46dfa06e9658dcc0b0dc87fe4685f14a2) |
| [Qwen/Qwen3-14B-FP8](https://huggingface.co/Qwen/Qwen3-14B-FP8) | `qwen3` | [`9a283b4`](https://huggingface.co/Qwen/Qwen3-14B-FP8/tree/9a283b4a5efbc09ce247e0ae5b02b744739e525a) |
| [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `qwen3` | [`b968826`](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) |
| [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | `qwen3` | [`1cfa9a7`](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) |
| [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `qwen3` | [`70d244c`](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) |
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | `qwen2` | [`989aa79`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | `qwen3` | [`c1899de`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) |
| [Qwen/Qwen3-30B-A3B-FP8](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8) | `qwen3_moe` | [`d206ba7`](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/tree/d206ba732169f29bb77fbf80fc2c4b81d4d30782) |

Qwen2.5-1.5B stands in for QwQ-32B, which has the same layout but needs a GPU with more
memory. **No published `qwen3_next` model was compared yet,** for the same reason. A tiny
one gives the same scores as Transformers.

**Qwen3.5-35B-A3B in FP8 does not match yet:** 1,300 of 1,310 in `F32`, with an average
error of 0.119. [The plan](TODO.md#start-here) says more.

Meta's own Llama files need a form to be filled in first, so two other models with
the same layout stand in for them. The one from DeepSeek has the position settings
of Llama 3.1.

## Chat templates

[`templates.py`](../tests/templates.py) fills in the chat templates of 133 published models
with Transformers 5.27: 17 chats each, with system messages, reasoning, several
languages and unusual orders. **All 2,261 prompts are the same here,** or refused by both.
Most of these models cannot run in `llm` yet, but their templates already work.

With Qwen3-0.6B in `F32`, six whole answers were also compared, with and without
reasoning, in English, Chinese and Russian. Reasoning, text and number of tokens are the
same as in Transformers.

## Speed

Tokens per second in `BF16`, one step at a time, with the best token copied back
to the CPU after each step:

On an NVIDIA RTX A6000:

| Model | 1 sequence | 64 sequences | A prompt of 2048 tokens |
|---|---|---|---|
| Qwen3.6-27B, FP8 | 20 | 280 | 1,691 |
| Qwen3.5-4B | 62 | 2,278 | 9,486 |
| Qwen3.5-2B | 129 | 4,956 | 19,316 |
| Qwen3.6-35B-A3B, FP8 | 85 | 1,138 | 5,752 |
| Qwen3-14B, FP8 | 39 | 583 | 3,440 |
| Qwen3-8B | 40 | 2,026 | 6,657 |
| Qwen3-4B | 70 | 3,363 | 11,609 |
| Qwen3-1.7B | 148 | 6,815 | 25,824 |

On an NVIDIA L40S:

| Model | 1 sequence | 64 sequences | A prompt of 2048 tokens |
|---|---|---|---|
| gpt-oss-20b, MXFP4 | 106 | 1,314 | 9,521 |
| DeepSeek-R1-Distill-Llama-8B | 45 | 2,282 | 11,705 |
| SmolLM2-1.7B-Instruct | 165 | 7,428 | 44,304 |
| Qwen3-0.6B | 301 | 13,230 | 79,161 |
| Qwen3-30B-A3B, FP8 | 95 | 891 | 7,393 |

## Do it yourself

```sh
python tests/reference.py real FOLDER TEXT reference.data
cargo run --release --features cuda,fetch --example compare FOLDER reference.data
```

This needs PyTorch and Transformers. For a model that is larger than the memory, use
`layers` in place of `real`. It loads one layer at a time and gives the same scores. It
also works for FP8, where Transformers itself stops with an error.
