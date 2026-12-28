# Models

Published models that were compared with Transformers, on an NVIDIA L40S.

A text of 355 tokens goes through the model: three quarters at once, and the rest
one token at a time, while a second sequence joins in the same steps. The table
shows how often the most likely next token is the same as in Transformers with
`F32`, and how far the scores are apart on average.

| Model | Type | Same best token | Average error |
|---|---|---|---|
| Qwen3-0.6B | `F32` | 531 of 531 | 0.00001 |
| | `BF16` | 511 of 531 (96%) | 0.047 |
| | `BF16`, in Transformers itself | 339 to 345 of 355 (95 to 97%) | 0.062 |

`BF16` rounds more than `F32`, so it cannot match exactly, here or in
Transformers. The two are about equally close. The range comes from two versions of
attention that Transformers has.

## Speed

Tokens per second in `BF16`, one step at a time, with the best token copied back
to the CPU after each step:

| Model | 1 sequence | 64 sequences | A prompt of 2048 tokens |
|---|---|---|---|
| Qwen3-0.6B | 301 | 13,230 | 79,161 |

## Do it yourself

```sh
python tests/reference.py real FOLDER TEXT reference.data
cargo run --release --features cuda,fetch --example compare FOLDER reference.data
```
