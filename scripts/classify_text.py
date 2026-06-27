#!/usr/bin/env python3
"""Classify new text with the saved fine-tuned model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
MAX_LENGTH = 192


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="+", help="Text to classify")
    args = parser.parse_args()
    text = " ".join(args.text)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()

    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = model(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        confidence, pred_id = torch.max(probs, dim=-1)

    label = model.config.id2label[int(pred_id)]
    print(f"label={label}")
    print(f"confidence={float(confidence):.3f}")


if __name__ == "__main__":
    main()
