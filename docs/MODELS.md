# Models

Published models that were compared with Transformers, on an NVIDIA L40S.

A text of about 355 tokens goes through the model: three quarters at once, and the rest
one token at a time, while a second sequence joins in the same steps. The table
shows how often the most likely next token is the same as in Transformers with
`F32`, and how far the scores are apart on average.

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
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | `qwen3` | [`c1899de`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) |
| [Qwen/Qwen3-30B-A3B-FP8](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8) | `qwen3_moe` | [`d206ba7`](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/tree/d206ba732169f29bb77fbf80fc2c4b81d4d30782) |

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

This needs PyTorch and Transformers. It does not work for Qwen3-30B-A3B-FP8 yet,
because Transformers stops with an error while it converts the FP8 weights to `F32`.
The scores for that model were calculated one layer at a time, with the same code from
Transformers.
