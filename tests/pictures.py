"""Writes what Transformers makes of pictures, for the tests to compare with.

    python tests/pictures.py sizes OUT                # only resizing and cutting
    python tests/pictures.py tiny [MODEL..]           # tests/data/pictures
    python tests/pictures.py real FOLDER OUT PICTURE..  # a published model

Needs torch, torchvision, pillow, transformers and safetensors.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoModelForImageTextToText,
    Exaone4_5_Config,
    Gemma3Config,
    Gemma4Config,
    Gemma4UnifiedConfig,
    Mistral3Config,
    Qwen3_5Config,
)
from transformers.models.gemma3.image_processing_gemma3 import Gemma3ImageProcessor
from transformers.models.gemma4 import image_processing_gemma4
from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor
from transformers.models.gemma4_unified import image_processing_gemma4_unified
from transformers.models.gemma4_unified.image_processing_gemma4_unified import Gemma4UnifiedImageProcessor
from transformers.models.pixtral.image_processing_pixtral import PixtralImageProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

# Fewer than it allows, for small models
image_processing_gemma4._SUPPORTED_SOFT_TOKENS += (12,)
image_processing_gemma4_unified._SUPPORTED_SOFT_TOKENS += (12,)

QWEN = dict(patch_size=16, merge_size=2, temporal_patch_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3)
COLORS = dict(
    image_mean=[0.48145466, 0.4578275, 0.40821073], image_std=[0.26862954, 0.26130258, 0.27577711]
)
GEMMA3 = dict(size=dict(height=32, width=32), image_mean=[0.5] * 3, image_std=[0.5] * 3)


def picture(width, height, seed=0):
    """Smooth shapes and some noise, as `[height, width, 3]`."""
    make = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    colors = [128 + 90 * torch.sin(x / (5 + 9 * c) + c) * torch.cos(y / (7 + 3 * c)) for c in range(3)]
    noise = torch.randint(-37, 38, (height, width, 3), generator=make)
    return (torch.stack(colors, -1) + noise).clamp(0, 255).to(torch.uint8)


def prepare(kind, processor, pixels, **options):
    """The patches as our code has them, `[patches, colors * y * x]`, from 0 to 255."""
    found = processor(images=[pixels.permute(2, 0, 1)], return_tensors="pt", **options)
    values = found["pixel_values"]
    mean, std = (torch.tensor(getattr(processor, name)).view(1, 3, 1) for name in ("image_mean", "image_std"))
    if kind in ("qwen3_5", "exaone4_5"):
        _, rows, columns = found["image_grid_thw"][0].tolist()
        size = processor.patch_size
        values = values.reshape(rows * columns, 3, 2, size * size)[:, :, 0]
        values = values * std + mean
    elif kind == "gemma3":
        size = {896: 14}.get(values.shape[3], 4)
        rows = columns = values.shape[3] // size
        values = values[0].unfold(1, size, size).unfold(2, size, size)
        values = values.permute(1, 2, 0, 3, 4).reshape(rows * columns, 3, -1) * std + mean
        values = grouped(values, rows, columns, 4 if size == 14 else 2)
    elif kind == "gemma4_unified":
        places = found["image_position_ids"][0]
        used = places[:, 0] >= 0
        rows, columns = (places[used].max(0).values.flip(0) + 1).tolist()
        values = values[0][used].reshape(rows * columns, -1, 3).transpose(1, 2)
    elif kind == "gemma4":
        places = found["image_position_ids"][0]
        used = places[:, 0] >= 0
        rows, columns = (places[used].max(0).values.flip(0) + 1).tolist()
        values = values[0][used].reshape(rows * columns, -1, 3).transpose(1, 2)
        values = grouped(values, rows, columns, processor.pooling_kernel_size)
    else:
        size = processor.patch_size["height"] if isinstance(processor.patch_size, dict) else processor.patch_size
        height, width = found["image_sizes"][0].tolist()
        rows, columns = height // size, width // size
        values = values[0].unfold(1, size, size).unfold(2, size, size)
        values = values.permute(1, 2, 0, 3, 4).reshape(rows * columns, 3, -1) * std + mean
        values = grouped(values, rows, columns, 2)
    pixels = (values.reshape(rows * columns, -1) * 255).round().to(torch.uint8)
    return found, pixels, (rows, columns)


def grouped(values, rows, columns, group):
    """Patches of a group come one after the other."""
    values = values.reshape(rows // group, group, columns // group, group, *values.shape[1:])
    return values.transpose(1, 2).flatten(0, 3)


def sizes(out):
    processors = {
        "qwen3_5": Qwen2VLImageProcessor(size=dict(shortest_edge=65536, longest_edge=1 << 19), **QWEN),
        "ministral3": PixtralImageProcessor(size=dict(longest_edge=700), patch_size=14 * 2, **COLORS),
        "gemma4": Gemma4ImageProcessor(patch_size=16, pooling_kernel_size=3, max_soft_tokens=280),
        "gemma3": Gemma3ImageProcessor(**GEMMA3 | dict(size=dict(height=896, width=896))),
        "gemma4_unified": Gemma4UnifiedImageProcessor(
            patch_size=16, pooling_kernel_size=3, max_soft_tokens=280
        ),
    }
    # `patch_size` there is only for the size. The cut below is 14.
    all = {}
    shapes = [(640, 480), (481, 333), (100, 37), (31, 300), (1301, 977), (704, 704), (1000, 28), (50, 50)]
    for number, (width, height) in enumerate(shapes):
        pixels = picture(width, height, number)
        all[f"{number}.picture"] = pixels
        for kind, processor in processors.items():
            if kind == "ministral3":
                found = processor(images=[pixels.permute(2, 0, 1)], return_tensors="pt")
                processor.patch_size, keep = 14, processor.patch_size
                height_, width_ = found["image_sizes"][0].tolist()
                mean, std = (torch.tensor(COLORS[n]).view(1, 3, 1) for n in ("image_mean", "image_std"))
                rows, columns = height_ // 14, width_ // 14
                values = found["pixel_values"][0].unfold(1, 14, 14).unfold(2, 14, 14)
                values = values.permute(1, 2, 0, 3, 4).reshape(rows * columns, 3, -1) * std + mean
                values = grouped(values, rows, columns, 2).reshape(rows * columns, -1)
                patches = (values * 255).round().to(torch.uint8)
                processor.patch_size = keep
            else:
                _, patches, (rows, columns) = prepare(kind, processor, pixels)
            all[f"{number}.{kind}"] = patches.contiguous()
            all[f"{number}.{kind}.size"] = torch.tensor([rows, columns], dtype=torch.int32)
    save_file(all, out)


TEXT = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=512,
    tie_word_embeddings=False,
    bos_token_id=None,
    eos_token_id=None,
    pad_token_id=0,
)
MARK, LINE, END, START = 60, 61, 62, 63
TINY = {
    "qwen3_5": (
        Qwen3_5Config(
            text_config=TEXT
            | dict(
                layer_types=["linear_attention", "full_attention"],
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                rope_parameters=dict(
                    rope_type="default",
                    rope_theta=10000.0,
                    partial_rotary_factor=0.75,
                    mrope_section=[2, 2, 2],
                    mrope_interleaved=True,
                ),
            ),
            vision_config=dict(
                depth=2,
                hidden_size=48,
                intermediate_size=64,
                num_heads=3,
                num_position_embeddings=36,
                out_hidden_size=32,
                patch_size=4,
                spatial_merge_size=2,
                temporal_patch_size=2,
                deepstack_visual_indexes=[],
            ),
            image_token_id=MARK,
            video_token_id=59,
            vision_start_token_id=58,
            vision_end_token_id=57,
            tie_word_embeddings=False,
        ),
        Qwen2VLImageProcessor(
            size=dict(shortest_edge=256, longest_edge=1600), **QWEN | dict(patch_size=4)
        ),
    ),
    "ministral3": (
        Mistral3Config(
            text_config=TEXT
            | dict(
                model_type="ministral3",
                pad_token_id=None,
                rope_parameters=dict(
                    rope_type="yarn",
                    rope_theta=10000.0,
                    factor=4.0,
                    original_max_position_embeddings=16,
                    beta_fast=32.0,
                    beta_slow=1.0,
                    mscale=1.0,
                    mscale_all_dim=1.0,
                    llama_4_scaling_beta=0.5,
                ),
            ),
            vision_config=dict(
                model_type="pixtral",
                hidden_act="silu",
                hidden_size=48,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=3,
                head_dim=16,
                patch_size=4,
                image_size=40,
                rope_parameters=dict(rope_type="default", rope_theta=10000.0),
            ),
            image_token_index=MARK,
            spatial_merge_size=2,
            vision_feature_layer=-1,
        ),
        PixtralImageProcessor(size=dict(longest_edge=40), patch_size=8, **COLORS),
    ),
    "gemma4": (
        Gemma4Config(
            text_config=TEXT
            | dict(
                layer_types=["sliding_attention", "full_attention"],
                hidden_size_per_layer_input=8,
                vocab_size_per_layer_input=64,
                num_kv_shared_layers=0,
                sliding_window=16,
            ),
            vision_config=dict(
                hidden_size=48,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=3,
                num_key_value_heads=3,
                head_dim=16,
                patch_size=4,
                pooling_kernel_size=3,
                position_embedding_size=64,
                use_clipped_linears=True,
                standardize=False,
            ),
            audio_config=None,
            image_token_id=MARK,
            boi_token_id=START,
            eoi_token_id=END,
            tie_word_embeddings=False,
        ),
        Gemma4ImageProcessor(patch_size=4, pooling_kernel_size=3, max_soft_tokens=12),
    ),
    "gemma4_large": (
        Gemma4Config(
            text_config=TEXT
            | dict(
                layer_types=["sliding_attention", "full_attention"],
                hidden_size_per_layer_input=0,
                vocab_size_per_layer_input=64,
                num_kv_shared_layers=0,
                sliding_window=8,
                use_bidirectional_attention="vision",
            ),
            vision_config=dict(
                hidden_size=48,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=3,
                num_key_value_heads=3,
                head_dim=16,
                patch_size=4,
                pooling_kernel_size=3,
                position_embedding_size=64,
                use_clipped_linears=False,
                standardize=True,
            ),
            audio_config=None,
            image_token_id=MARK,
            boi_token_id=START,
            eoi_token_id=END,
            tie_word_embeddings=False,
        ),
        Gemma4ImageProcessor(patch_size=4, pooling_kernel_size=3, max_soft_tokens=12),
    ),
    "gemma3": (
        Gemma3Config(
            text_config=TEXT
            | dict(
                layer_types=["sliding_attention", "full_attention"],
                # Fewer than a picture has
                sliding_window=8,
                query_pre_attn_scalar=16,
            ),
            vision_config=dict(
                hidden_size=48,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=3,
                patch_size=4,
                image_size=32,
                vision_use_head=False,
            ),
            mm_tokens_per_image=16,
            image_token_id=MARK,
            boi_token_id=START,
            eoi_token_id=END,
            tie_word_embeddings=False,
        ),
        Gemma3ImageProcessor(**GEMMA3),
    ),
    "gemma4_unified": (
        Gemma4UnifiedConfig(
            text_config=TEXT
            | dict(
                layer_types=["sliding_attention", "full_attention"],
                num_kv_shared_layers=0,
                sliding_window=8,
                use_bidirectional_attention="vision",
            ),
            vision_config=dict(
                mm_embed_dim=48,
                mm_posemb_size=64,
                output_proj_dims=48,
                patch_size=4,
                pooling_kernel_size=3,
            ),
            audio_config=None,
            image_token_id=MARK,
            boi_token_id=START,
            eoi_token_id=END,
            tie_word_embeddings=False,
        ),
        Gemma4UnifiedImageProcessor(patch_size=4, pooling_kernel_size=3, max_soft_tokens=12),
    ),
    "exaone4_5": (
        Exaone4_5_Config(
            text_config=TEXT
            | dict(
                model_type="exaone4_5_text",
                layer_types=["sliding_attention", "full_attention"],
                sliding_window=8,
                sliding_window_pattern="LG",
                rope_parameters=dict(rope_type="default", rope_theta=10000.0),
            ),
            vision_config=dict(
                depth=2,
                hidden_size=64,
                intermediate_size=96,
                num_heads=4,
                num_key_value_heads=2,
                out_hidden_size=32,
                patch_size=4,
                spatial_merge_size=2,
                temporal_patch_size=2,
                # Two groups, so that there are windows of four shapes
                window_size=16,
                fullatt_block_indexes=[1],
            ),
            image_token_id=MARK,
            video_token_id=59,
            vision_start_token_id=58,
            vision_end_token_id=57,
            tie_word_embeddings=False,
        ),
        Qwen2VLImageProcessor(
            size=dict(shortest_edge=256, longest_edge=1600), **QWEN | COLORS | dict(patch_size=4)
        ),
    ),
}


def placed(kind, rows, columns):
    """The tokens of a picture, with its size in groups."""
    if kind == "ministral3":
        lines = [[MARK] * columns + [LINE] for _ in range(rows)]
        return sum(lines, [])[:-1] + [END]
    marks = [MARK] * (rows * columns)
    return [START, *marks, END] if kind.startswith("gemma4") else marks


def look(kind, model, found):
    """The vectors of one picture."""
    if kind in ("qwen3_5", "exaone4_5"):
        out = model.model.get_image_features(found["pixel_values"], found["image_grid_thw"])
    elif kind == "gemma3":
        out = model.model.get_image_features(found["pixel_values"])
    elif kind.startswith("gemma4"):
        out = model.model.get_image_features(found["pixel_values"], found["image_position_ids"])
    else:
        out = model.model.get_image_features(found["pixel_values"], image_sizes=found["image_sizes"])
    out = getattr(out, "pooler_output", out)
    out = torch.cat(list(out)) if isinstance(out, (list, tuple)) else out
    return out.flatten(0, -2)


def extra(kind, all_found, tokens, mark):
    """What the model needs to know about pictures."""
    if kind == "gemma3":
        pixels = torch.cat([f["pixel_values"] for f in all_found])
        return dict(pixel_values=pixels, token_type_ids=(tokens == mark).int())
    if kind in ("qwen3_5", "exaone4_5"):
        both = {name: torch.cat([f[name] for f in all_found]) for name in ("pixel_values", "image_grid_thw")}
        if kind == "exaone4_5":
            return both
        return both | dict(mm_token_type_ids=(tokens == mark).int())
    if kind.startswith("gemma4"):
        both = {name: torch.cat([f[name] for f in all_found]) for name in ("pixel_values", "image_position_ids")}
        return both | dict(mm_token_type_ids=(tokens == mark).int())
    height = max(f["pixel_values"].shape[2] for f in all_found)
    width = max(f["pixel_values"].shape[3] for f in all_found)
    fill = lambda x: torch.nn.functional.pad(x, (0, width - x.shape[3], 0, height - x.shape[2]))
    return dict(
        pixel_values=torch.cat([fill(f["pixel_values"]) for f in all_found]),
        image_sizes=torch.cat([torch.as_tensor(f["image_sizes"]) for f in all_found]),
    )


def masked(kind, model, inputs):
    """Gemma 4 12B makes the right masks only in `generate`. Without them, parts of a picture also
    see later ones in layers without a window."""
    if kind != "gemma4_unified":
        return inputs
    tokens = inputs["input_ids"]
    count = tokens.shape[1]
    masks = model.create_masks_for_generate(
        config=model.config,
        inputs_embeds=torch.zeros(1, count, 1, dtype=model.dtype, device=tokens.device),
        attention_mask=None,
        cache=None,
        position_ids=torch.arange(count, device=tokens.device)[None],
        mm_token_type_ids=inputs["mm_token_type_ids"],
    )
    return {**inputs, "attention_mask": masks}


@torch.no_grad()
def tiny(*names):
    for name in names or TINY:
        config, processor = TINY[name]
        folder = Path(__file__).parent / "data" / "pictures" / name
        folder.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(0)
        options = dict(dtype=torch.float32, attn_implementation="eager")
        model = AutoModelForImageTextToText.from_config(config, **options).eval()
        for weight in model.parameters():
            if weight.dim() >= 2:
                weight.normal_(std=0.3)
            else:
                weight.uniform_(0.5, 1.5)
        for part, weight in model.named_buffers():
            if part.endswith("layer_scalar"):
                weight.uniform_(0.5, 1.5)
            if part.endswith(("std_bias", "std_scale")):
                weight.uniform_(0.5, 1.5)
            # So that both limits change something
            if part.endswith(("input_min", "output_min")):
                weight.fill_(-1.5)
            if part.endswith(("input_max", "output_max")):
                weight.fill_(1.25)
        model.save_pretrained(folder)
        (folder / "generation_config.json").unlink(missing_ok=True)

        # Newer versions of Transformers write this in another way than Google.
        file = folder / "config.json"
        config = json.loads(file.read_text())
        text = config["text_config"]
        for sizes in text.pop("per_layer_config", {}).values():
            text["global_head_dim"] = sizes["head_dim"]
            text["num_global_key_value_heads"] = sizes.get("num_key_value_heads")
        if name == "exaone4_5":
            text["model_type"] = "exaone4_5_text"
        file.write_text(json.dumps(config, indent=2) + "\n")

        settings = processor.to_dict()
        keep = "size", "patch_size", "merge_size", "temporal_patch_size", "image_mean", "image_std"
        keep += "max_soft_tokens", "pooling_kernel_size"
        settings = {key: settings[key] for key in keep if settings.get(key) is not None}
        if name in ("qwen3_5", "exaone4_5"):
            settings["size"] = dict(shortest_edge=256, longest_edge=1600)
            file = "preprocessor_config.json"
        else:
            file, settings = "processor_config.json", {"image_processor": settings}
        (folder / file).write_text(json.dumps(settings, indent=2) + "\n")

        # Two pictures of different shapes, with text before, between and after them
        save, all_found, tokens = {}, [], torch.randint(1, 50, (5,)).tolist()
        for number, (width, height) in enumerate([(47, 30), (21, 40)]):
            pixels = picture(width, height, number)
            found = processor(images=[pixels.permute(2, 0, 1)], return_tensors="pt")
            vectors = look(name, model, found)
            if name == "gemma3":
                rows = columns = 4
            elif name == "gemma4_unified":
                columns, rows = (found["image_position_ids"][0].max(0).values + 1).tolist()
            elif name in ("qwen3_5", "exaone4_5"):
                rows, columns = (found["image_grid_thw"][0, 1:] // 2).tolist()
            elif name.startswith("gemma4"):
                places = found["image_position_ids"][0]
                columns, rows = ((places.max(0).values + 1) // 3).tolist()
            else:
                rows, columns = (torch.as_tensor(found["image_sizes"][0]) // 8).tolist()
            assert rows * columns == len(vectors), (rows, columns, vectors.shape)
            tokens += placed(name, rows, columns) + torch.randint(1, 50, (4 + number,)).tolist()
            all_found.append(found)
            save |= {f"picture.{number}": pixels, f"vectors.{number}": vectors.contiguous()}
        tokens = torch.tensor([tokens])
        inputs = extra(name, all_found, tokens, MARK)
        save["tokens"] = tokens[0].int()
        save["scores"] = model(**masked(name, model, dict(input_ids=tokens, **inputs))).logits[0]
        written = model.generate(input_ids=tokens, **inputs, do_sample=False, max_new_tokens=24)
        save["written"] = written[0, tokens.shape[1] :].int()
        save_file({key: value.contiguous() for key, value in save.items()}, folder / "expected.data")
        print(name, tokens.shape[1], "tokens, then", save["written"].tolist())


@torch.no_grad()
def real(folder, out, *pictures, text="What is in this picture?", kinds=("float32", "bfloat16")):
    from PIL import Image, ImageOps
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(folder)
    save = {}
    for kind in kinds:
        model = AutoModelForImageTextToText.from_pretrained(
            folder, dtype=getattr(torch, kind), device_map="auto", attn_implementation="eager"
        ).eval()
        name = {"mistral3": "ministral3"}.get(model.config.model_type, model.config.model_type)
        for number, path in enumerate(pictures):
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            content = [{"type": "image", "image": image}, {"type": "text", "text": text}]
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            found = {key: value for key, value in inputs.items() if "image" in key or "pixel" in key}
            found = {k: v.to(model.dtype) if k == "pixel_values" else v for k, v in found.items()}
            inputs |= found
            save[f"{number}.tokens"] = inputs["input_ids"][0].int().cpu()
            values = torch.tensor(list(image.getdata()), dtype=torch.uint8)
            values = values.reshape(image.height, image.width, 3)
            # As the processor for text and pictures together calls it
            options = {"patch_size": 28} if name == "ministral3" else {}
            pixels = prepare(name, processor.image_processor, values, **options)[1]
            save[f"{number}.pixels"] = pixels.contiguous()
            save[f"{number}.{kind}.vectors"] = look(name, model, found).float().cpu().contiguous()
            scores = model(**masked(name, model, inputs), logits_to_keep=1).logits[0].float().cpu()
            save[f"{number}.{kind}.scores"] = scores.contiguous()
            written = model.generate(**inputs, do_sample=False, max_new_tokens=60)
            written = written[0, inputs["input_ids"].shape[1] :]
            save[f"{number}.{kind}.written"] = written.int().cpu()
            print(kind, path, len(inputs["input_ids"][0]), repr(processor.decode(written)[:300]))
        del model
        torch.cuda.empty_cache()
    save_file(save, out)


if __name__ == "__main__":
    {"sizes": sizes, "tiny": tiny, "real": real}[sys.argv[1]](*sys.argv[2:])
