"""Export DeiT attention rollout and the exact evaluation crops for test products."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from src.data.evaluation import write_csv
from src.data.manifest import load_manifest
from src.vision.data import read_image
from src.vision.models import build_model


def rollout(attentions, grid_size):
    """Aggregate heads and residual attention, then project CLS onto image patches."""
    identity = torch.eye(attentions[0].shape[-1], dtype=torch.float32)
    joint = identity
    for layer in attentions:
        attention = layer[0].detach().cpu().float().mean(dim=0) + identity
        attention /= attention.sum(dim=-1, keepdim=True)
        joint = attention @ joint
    patches = joint[0, 1:].reshape(grid_size, grid_size)
    spread = patches.max() - patches.min()
    return (patches - patches.min()) / spread.clamp_min(torch.finfo(patches.dtype).eps)


def overlay(image, attention):
    mask = Image.fromarray((attention.numpy() * 170).round().astype(np.uint8))
    mask = mask.resize(image.size, Image.Resampling.BILINEAR)
    color = Image.new("RGB", image.size, (255, 74, 30))
    result = Image.composite(color, image, mask)
    pair = Image.new("RGB", (image.width * 2 + 8, image.height), "white")
    pair.paste(image, (0, 0))
    pair.paste(result, (image.width + 8, 0))
    return pair


@torch.inference_mode()
def export_maps(data_dir, checkpoint, config, row_ids, output):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    partitions = load_manifest(data_dir / "manifest.csv")
    codes = {row.class_index: row.prdtypecode for row in partitions["train"]}
    test = {row.row_id: row for row in partitions["test"]}
    if len(set(row_ids)) != len(row_ids) or not set(row_ids).issubset(test):
        raise ValueError("Indiquez des identifiants distincts du test interne.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["class_codes"] != codes:
        raise ValueError("Les classes du checkpoint diffèrent du manifeste.")

    model, _, _, transform = build_model("deit", config, codes)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    model.classifier.set_attn_implementation("eager")
    patch_size = model.classifier.config.patch_size
    normalizer = transform.transforms[-1]
    mean = torch.as_tensor(normalizer.mean)[:, None, None]
    std = torch.as_tensor(normalizer.std)[:, None, None]
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for row_id in row_ids:
        row = test[row_id]
        pixels = transform(read_image(data_dir / row.image_path))
        outputs = model.classifier(pixel_values=pixels.unsqueeze(0), output_attentions=True)
        grid_size = pixels.shape[-1] // patch_size
        attention = rollout(outputs.attentions, grid_size)
        rgb = (pixels * std + mean).clamp(0, 1).mul(255).round().to(torch.uint8)
        image = to_pil_image(rgb)
        filename = f"{row_id}.png"
        overlay(image, attention).save(output / filename)
        predicted = codes[outputs.logits.argmax(dim=-1).item()]
        summaries.append((row_id, row.prdtypecode, predicted, filename))
    write_csv(output / "attention.csv", ["row_id", "true_prdtypecode", "predicted_prdtypecode", "file"], summaries)
    print(f"{len(summaries)} cartes dans {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/vision_deit.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("row_ids", nargs="+", help="Identifiants row_id de la partition test.")
    args = parser.parse_args()
    run = args.data_dir / "results" / "vision" / "deit"
    checkpoint = args.checkpoint or run / "model.pt"
    output = args.output or run / "attention"
    config = json.loads(args.config.read_text(encoding="utf-8"))
    export_maps(args.data_dir, checkpoint, config, args.row_ids, output)


if __name__ == "__main__":
    main()
