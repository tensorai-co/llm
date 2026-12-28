"""Writes the scores that Transformers gives, for the tests to compare with.

    python tests/reference.py tiny                    # tests/data
    python tests/reference.py real FOLDER TEXT OUT    # a published model

Needs torch, transformers and safetensors.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config

TINY = {
    "qwen3": Qwen3Config,
}
SIZES = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=128,
)


def scores(model, tokens):
    with torch.inference_mode():
        return model(tokens[None].to(model.device)).logits[0].float().cpu()


def tiny():
    for name, config in TINY.items():
        folder = Path(__file__).parent / "data" / name
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(
            config(**SIZES), dtype=torch.float32, attn_implementation="eager"
        ).eval()
        # Larger weights than usual, so that every part changes the scores
        with torch.no_grad():
            for weight in model.parameters():
                if weight.dim() == 2:
                    weight.normal_(std=0.3)
                else:
                    weight.uniform_(0.5, 1.5)
        model.save_pretrained(folder)
        (folder / "generation_config.json").unlink()
        tokens = torch.randint(0, SIZES["vocab_size"], (40,))
        found = {"tokens": tokens.int(), "scores": scores(model, tokens)}
        save_file(found, folder / "expected.data")


def real(folder, text, out):
    tokens = AutoTokenizer.from_pretrained(folder)(Path(text).read_text()).input_ids
    tokens = torch.tensor(tokens)
    found = {"tokens": tokens.int()}
    for name in "float32", "bfloat16":
        model = AutoModelForCausalLM.from_pretrained(
            folder, dtype=getattr(torch, name), attn_implementation="eager"
        )
        found[name] = scores(model.cuda().eval(), tokens)
        del model
    save_file(found, out)


if __name__ == "__main__":
    {"tiny": tiny, "real": real}[sys.argv[1]](*sys.argv[2:])
