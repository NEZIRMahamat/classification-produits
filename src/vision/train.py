"""Fine-tune ResNet-50 or DeiT-Tiny on the shared image partitions."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader

from src.data.evaluation import write_evaluation
from src.data.manifest import load_manifest
from src.vision.data import ProductImages
from src.vision.models import build_model


@torch.inference_mode()
def evaluate(model, loader, device, output_dir):
    model.eval()
    predictions = []
    for images, _ in loader:
        predictions.extend(model(images.to(device)).argmax(dim=1).tolist())
    return write_evaluation(output_dir, loader.dataset.rows, predictions)


def train(args, config, output):
    torch.manual_seed(config["seed"])
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    if config["epochs"] < 1:
        raise ValueError("Le nombre d’époques doit être positif.")

    partitions = load_manifest(args.data_dir / "manifest.csv")
    train_labels = [row.class_index for row in partitions["train"]]
    codes = {row.class_index: row.prdtypecode for row in partitions["train"]}
    model, trainable, train_transform, eval_transform = build_model(args.model, config, codes)
    indices = sorted(codes)
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.asarray(indices), y=train_labels,
    )
    train_loader = DataLoader(
        ProductImages(args.data_dir, partitions["train"], train_transform),
        batch_size=config["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(config["seed"]),
        num_workers=config["workers"], persistent_workers=config["workers"] > 0,
    )
    val_loader = DataLoader(
        ProductImages(args.data_dir, partitions["validation"], eval_transform),
        batch_size=config["batch_size"], num_workers=config["workers"],
    )
    model.requires_grad_(False)
    for module in trainable:
        module.requires_grad_(True)
    model.to(device)

    loss_fn = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device),
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "model.pt"
    history = []
    best_f1 = -1.0
    start = monotonic()
    print(f"{device}: {len(train_loader.dataset)} images train, {len(train_loader)} lots/époque.", flush=True)
    for epoch in range(1, config["epochs"] + 1):
        # Keep pretrained batch-normalization statistics in the frozen blocks.
        model.eval()
        for module in trainable:
            module.train()
        for step, (images, labels) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            if step == 1 or step % 50 == 0 or step == len(train_loader):
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"Perte non finie à l’époque {epoch}, lot {step}.")
                print(
                    f"Époque {epoch}/{config['epochs']}, lot {step}/{len(train_loader)}, "
                    f"loss={loss_value:.4f}, {monotonic() - start:.0f} s",
                    flush=True,
                )
        metrics = evaluate(model, val_loader, device, output / "validation" / f"epoch_{epoch}")
        history.append({"epoch": epoch, **metrics})
        print(f"Validation : {metrics}", flush=True)
        if metrics["f1_weighted"] > best_f1:
            best_f1 = metrics["f1_weighted"]
            best_epoch = epoch
            torch.save({"state_dict": model.state_dict(), "class_codes": codes}, checkpoint)

    metadata = {
        "architecture": args.model,
        "config": config,
        "device": str(device),
        "class_weights": {codes[index]: float(class_weights[index]) for index in indices},
        "best_epoch": best_epoch,
        "validation": history,
        "training_seconds_including_validation": round(monotonic() - start, 1),
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.evaluate_test:
        del train_loader, optimizer
        if best_epoch != config["epochs"]:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["state_dict"])
        test_loader = DataLoader(
            ProductImages(args.data_dir, partitions["test"], eval_transform),
            batch_size=config["batch_size"], num_workers=config["workers"],
        )
        print(f"Test : {evaluate(model, test_loader, device, output / 'test')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("resnet", "deit"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--evaluate-test", action="store_true", help="Évaluer aussi le test une fois les réglages fixés.")
    args = parser.parse_args()
    config_path = args.config or Path(f"configs/vision_{args.model}.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = args.output or args.data_dir / "results" / "vision" / args.model
    train(args, config, output)


if __name__ == "__main__":
    main()
