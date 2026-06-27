#!/usr/bin/env python3
"""Fine-tune DistilBERT on the Hacker News label dataset."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "hn_comments_labeled.csv"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "model"

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 192
BATCH_SIZE = 16
EPOCHS = 6
LEARNING_RATE = 2e-5
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer: AutoTokenizer) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=SEED,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def evaluate(
    model: AutoModelForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int], list[float], float]:
    model.eval()
    all_true: list[int] = []
    all_pred: list[int] = []
    all_conf: list[float] = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            total_loss += float(outputs.loss.item())
            probs = torch.softmax(outputs.logits, dim=-1)
            conf, pred = torch.max(probs, dim=-1)
            all_true.extend(batch["labels"].detach().cpu().tolist())
            all_pred.extend(pred.detach().cpu().tolist())
            all_conf.extend(conf.detach().cpu().tolist())

    avg_loss = total_loss / max(len(loader), 1)
    return all_true, all_pred, all_conf, avg_loss


def save_confusion_matrix(matrix: np.ndarray, labels: list[str], out_path: Path) -> None:
    cell = 120
    left = 230
    top = 120
    right_pad = 40
    bottom_pad = 80
    width = left + cell * len(labels) + right_pad
    height = top + cell * len(labels) + bottom_pad
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    title_font = ImageFont.load_default(size=22)
    label_font = ImageFont.load_default(size=13)
    value_font = ImageFont.load_default(size=24)

    draw.text((left, 30), "Fine-tuned DistilBERT Confusion Matrix", fill="black", font=title_font)
    draw.text((left + cell, 75), "Predicted label", fill="black", font=font)
    draw.text((25, top + cell), "True label", fill="black", font=font)
    max_value = max(int(matrix.max()), 1)

    for col, label in enumerate(labels):
        x = left + col * cell + cell // 2
        draw.text((x - 45, top - 45), label.replace("_", "\n"), fill="black", font=label_font)

    for row, label in enumerate(labels):
        y = top + row * cell + cell // 2 - 10
        draw.text((35, y), label, fill="black", font=label_font)

    for row in range(len(labels)):
        for col in range(len(labels)):
            value = int(matrix[row, col])
            intensity = int(245 - (value / max_value) * 145)
            color = (intensity, intensity + 5, 255)
            x0 = left + col * cell
            y0 = top + row * cell
            x1 = x0 + cell
            y1 = y0 + cell
            draw.rectangle([x0, y0, x1, y1], fill=color, outline=(80, 80, 110))
            text = str(value)
            bbox = draw.textbbox((0, 0), text, font=value_font)
            draw.text(
                (x0 + (cell - (bbox[2] - bbox[0])) / 2, y0 + (cell - (bbox[3] - bbox[1])) / 2),
                text,
                fill="black",
                font=value_font,
            )

    image.save(out_path)


def main() -> None:
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"])
    labels = sorted(df["label"].unique().tolist())
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    df["label_id"] = df["label"].map(label2id)

    train_df, val_df, test_df = split_data(df)
    train_df.to_csv(RESULTS_DIR / "train_split.csv", index=False)
    val_df.to_csv(RESULTS_DIR / "validation_split.csv", index=False)
    test_df.to_csv(RESULTS_DIR / "test_split.csv", index=False)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    device = pick_device()
    model.to(device)
    print(f"device={device}")
    print(f"labels={labels}")
    print(f"splits train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    train_loader = DataLoader(
        TextDataset(train_df["text"].tolist(), train_df["label_id"].tolist(), tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TextDataset(val_df["text"].tolist(), val_df["label_id"].tolist(), tokenizer),
        batch_size=BATCH_SIZE,
    )
    test_loader = DataLoader(
        TextDataset(test_df["text"].tolist(), test_df["label_id"].tolist(), tokenizer),
        batch_size=BATCH_SIZE,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_train_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            outputs = model(**batch)
            outputs.loss.backward()
            optimizer.step()
            total_train_loss += float(outputs.loss.item())

        val_true, val_pred, _val_conf, val_loss = evaluate(model, val_loader, device)
        epoch_record = {
            "epoch": epoch,
            "train_loss": total_train_loss / max(len(train_loader), 1),
            "validation_loss": val_loss,
            "validation_accuracy": accuracy_score(val_true, val_pred),
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record, indent=2))

    test_true, test_pred, test_conf, test_loss = evaluate(model, test_loader, device)
    report = classification_report(test_true, test_pred, target_names=labels, output_dict=True, zero_division=0)
    matrix = confusion_matrix(test_true, test_pred, labels=list(range(len(labels))))
    save_confusion_matrix(matrix, labels, RESULTS_DIR / "confusion_matrix.png")

    predictions = test_df.copy()
    predictions["true_label"] = [id2label[idx] for idx in test_true]
    predictions["predicted_label"] = [id2label[idx] for idx in test_pred]
    predictions["confidence"] = test_conf
    predictions["correct"] = predictions["true_label"] == predictions["predicted_label"]
    predictions.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    result = {
        "model_name": MODEL_NAME,
        "seed": SEED,
        "hyperparameters": {
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "max_length": MAX_LENGTH,
        },
        "label2id": label2id,
        "split_sizes": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "train_label_distribution": train_df["label"].value_counts().to_dict(),
        "validation_label_distribution": val_df["label"].value_counts().to_dict(),
        "test_label_distribution": test_df["label"].value_counts().to_dict(),
        "history": history,
        "fine_tuned": {
            "test_loss": test_loss,
            "accuracy": accuracy_score(test_true, test_pred),
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
        },
        "baseline": {
            "status": "not_run",
            "reason": "GROQ_API_KEY was not available in the local environment.",
        },
    }
    with (RESULTS_DIR / "evaluation_results.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    print("test accuracy", result["fine_tuned"]["accuracy"])
    print("wrote", RESULTS_DIR / "evaluation_results.json")
    print("wrote", RESULTS_DIR / "confusion_matrix.png")
    print("wrote", RESULTS_DIR / "test_predictions.csv")


if __name__ == "__main__":
    main()
