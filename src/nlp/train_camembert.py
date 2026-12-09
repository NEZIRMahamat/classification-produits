"""Fine-tune CamemBERT on the shared train/validation/test splits."""

import argparse
import json
import random
from itertools import chain
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.data.evaluation import write_evaluation
from src.data.manifest import load_manifest
from src.nlp.text import load_product_texts


def encode_partition(tokenizer, rows, texts, max_length):
    examples = [texts[row.row_id] for row in rows]
    titles = tokenizer(
        [text.designation for text in examples], add_special_tokens=False, verbose=False,
    )["input_ids"]
    descriptions = tokenizer(
        [text.description for text in examples], add_special_tokens=False, verbose=False,
    )["input_ids"]
    special_tokens = tokenizer.num_special_tokens_to_add()
    budget = max_length - special_tokens
    records = []
    lengths = []
    for row, title, description in zip(rows, titles, descriptions, strict=True):
        kept_title = title[:budget]
        kept_description = description[:budget - len(kept_title)]
        input_ids = tokenizer.build_inputs_with_special_tokens(kept_title + kept_description)
        records.append({"input_ids": input_ids, "labels": row.class_index})
        lengths.append(len(title) + len(description) + special_tokens)

    # Group similarly sized sequences so each batch pads fewer tokens.
    order = sorted(range(len(records)), key=lambda index: len(records[index]["input_ids"]))
    return [rows[index] for index in order], [records[index] for index in order], lengths


def smoke_sample(rows, per_class):
    counts = {}
    sample = []
    for row in rows:
        count = counts.get(row.class_index, 0)
        if count < per_class:
            sample.append(row)
            counts[row.class_index] = count + 1
    return sample


def batches(records, collate, batch_size, device, rng=None):
    starts = list(range(0, len(records), batch_size))
    if rng is not None:
        rng.shuffle(starts)
    for start in starts:
        batch = collate(records[start:start + batch_size])
        yield {name: data.to(device) for name, data in batch.items()}


@torch.inference_mode()
def evaluate(model, rows, records, collate, batch_size, device, output_dir):
    model.eval()
    predictions = []
    for batch in batches(records, collate, batch_size, device):
        batch.pop("labels")
        predictions.extend(model(**batch).logits.argmax(dim=-1).tolist())
    return write_evaluation(output_dir, rows, predictions)


def train(args, config, output):
    torch.manual_seed(config["seed"])
    rng = random.Random(config["seed"])
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(args.device)
    max_length, batch_size, epochs = (config[key] for key in ("max_length", "batch_size", "epochs"))
    if max_length < 8 or max_length % 8 or batch_size < 1 or epochs < 1:
        raise ValueError("max_length doit être un multiple de 8 et batch_size/epochs doivent être positifs.")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    partitions = load_manifest(args.data_dir / "manifest.csv")
    splits = ["train", "validation", "test"] if args.evaluate_test else ["train", "validation"]
    if args.smoke:
        partitions["train"] = smoke_sample(partitions["train"], 2)
        partitions["validation"] = smoke_sample(partitions["validation"], 1)
        epochs = 1
    codes = {row.class_index: row.prdtypecode for row in partitions["train"]}
    texts = load_product_texts(
        args.data_dir / "X_train_update.csv",
        chain.from_iterable(partitions[name] for name in splits),
    )
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
    if max_length > tokenizer.model_max_length:
        raise ValueError(f"max_length dépasse la limite du tokenizer ({tokenizer.model_max_length}).")
    collate = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    encoded = {name: encode_partition(tokenizer, partitions[name], texts, max_length) for name in splits}
    del texts
    train_rows, train_records, lengths = encoded["train"]
    lengths = np.asarray(lengths)
    length_stats = {
        "train_examples": len(lengths),
        "median_tokens": float(np.median(lengths)),
        "p95_tokens": float(np.percentile(lengths, 95)),
        "truncation_rates": {
            str(limit): float(np.mean(lengths > limit)) for limit in sorted({64, 96, 128, 256, max_length})
        },
    }

    model = AutoModelForSequenceClassification.from_pretrained(
        config["model"],
        revision=config["revision"],
        num_labels=len(codes),
        id2label=codes,
        label2id={code: index for index, code in codes.items()},
        use_safetensors=True,
    )
    layers = model.base_model.encoder.layer
    trainable_layers = config["trainable_layers"]
    if not 1 <= trainable_layers <= len(layers):
        raise ValueError(f"trainable_layers doit être compris entre 1 et {len(layers)}.")
    frozen_modules = [model.base_model.embeddings, *layers[:len(layers) - trainable_layers]]
    for module in frozen_modules:
        module.requires_grad_(False)
    model.to(device)

    indices = sorted(codes)
    weights = compute_class_weight(
        class_weight="balanced", classes=np.asarray(indices), y=[row.class_index for row in train_rows],
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config["learning_rate"], weight_decay=0.01,
    )
    steps = (len(train_records) + batch_size - 1) // batch_size
    scheduler = get_linear_schedule_with_warmup(optimizer, steps * epochs // 10, steps * epochs)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "model"
    best_f1 = -1.0
    history = []
    start = monotonic()
    print(f"{device}: {len(train_records)} train, {steps} lots/époque, {trainable_layers} couches ajustées.", flush=True)
    print(f"Longueur des entrées train : {length_stats}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        for module in frozen_modules:
            module.eval()
        for step, batch in enumerate(batches(train_records, collate, batch_size, device, rng), 1):
            labels = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if step == 1 or step % 50 == 0 or step == steps:
                print(f"Époque {epoch}/{epochs}, lot {step}/{steps}, loss={loss.item():.4f}, {monotonic() - start:.0f} s", flush=True)

        validation_rows, validation_records, _ = encoded["validation"]
        metrics = evaluate(
            model, validation_rows, validation_records, collate, batch_size, device, output / "validation" / f"epoch_{epoch}",
        )
        history.append({"epoch": epoch, **metrics})
        print(f"Validation : {metrics}", flush=True)
        if metrics["f1_weighted"] > best_f1:
            best_f1 = metrics["f1_weighted"]
            best_epoch = epoch
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)

    metadata = {
        "config": {**config, "epochs": epochs},
        "device": str(device),
        "smoke": args.smoke,
        "length_stats": length_stats,
        "class_weights": {codes[index]: float(weights[index]) for index in indices},
        "best_epoch": best_epoch,
        "validation": history,
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.evaluate_test:
        if best_epoch != epochs:
            del optimizer, scheduler, frozen_modules, layers, model
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device)
        test_rows, test_records, _ = encoded["test"]
        print(f"Test : {evaluate(model, test_rows, test_records, collate, batch_size, device, output / 'test')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/nlp_camembert.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--smoke", action="store_true", help="Vérifier le pipeline avec 2 produits train par classe.")
    parser.add_argument("--evaluate-test", action="store_true", help="Évaluer aussi le test une fois les réglages fixés.")
    args = parser.parse_args()
    if args.smoke and args.evaluate_test:
        parser.error("--smoke ne peut pas produire de scores sur le test.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output or args.data_dir / "results" / "nlp" / ("camembert_smoke" if args.smoke else "camembert")
    train(args, config, output)


if __name__ == "__main__":
    main()
