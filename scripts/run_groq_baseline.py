#!/usr/bin/env python3
"""Run the required zero-shot Groq baseline on the locked test split."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
TEST_SPLIT = RESULTS_DIR / "test_split.csv"
EVAL_JSON = RESULTS_DIR / "evaluation_results.json"

LABELS = [
    "opinion_argument",
    "personal_experience",
    "question_request",
    "technical_explanation",
]

PROMPT = """Classify this Hacker News comment into exactly one label.

Labels:
- technical_explanation: explains a technical system, implementation detail, performance issue, security issue, or engineering tradeoff.
- personal_experience: mainly reports the author's own work, user, project, or lived experience.
- opinion_argument: mainly makes an evaluative claim, criticism, prediction, recommendation, or argument.
- question_request: mainly asks for information, clarification, recommendations, evidence, or help.

Decision rules:
1. If the main purpose is asking for information, output question_request.
2. If the main purpose is reporting the author's own experience, output personal_experience.
3. If the main purpose is explaining a technical mechanism or concrete technical detail, output technical_explanation.
4. Otherwise, if it mainly evaluates, recommends, criticizes, predicts, or argues, output opinion_argument.

Output only the label name and nothing else.

Comment:
{text}
"""


def normalize_label(value: str) -> str | None:
    cleaned = value.strip().lower()
    cleaned = re.sub(r"[^a-z_ ]", "", cleaned)
    for label in LABELS:
        if label in cleaned:
            return label
    return None


def main() -> None:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY is not set; cannot run the required Groq baseline.")

    try:
        from groq import Groq
    except ImportError as exc:
        raise SystemExit("Install the Groq client first: pip install groq") from exc

    if not TEST_SPLIT.exists():
        raise SystemExit(f"Missing {TEST_SPLIT}. Run scripts/train_distilbert.py first to lock the split.")

    client = Groq(api_key=api_key)
    test_df = pd.read_csv(TEST_SPLIT)
    predictions: list[str | None] = []
    raw_outputs: list[str] = []

    for idx, row in test_df.iterrows():
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": PROMPT.format(text=row["text"])}],
            temperature=0,
            max_tokens=12,
        )
        raw = response.choices[0].message.content or ""
        label = normalize_label(raw)
        raw_outputs.append(raw)
        predictions.append(label)
        print(f"{idx + 1}/{len(test_df)} true={row['label']} pred={label} raw={raw!r}")
        time.sleep(0.25)

    out = test_df.copy()
    out["baseline_raw_output"] = raw_outputs
    out["baseline_predicted_label"] = predictions
    out["baseline_parseable"] = out["baseline_predicted_label"].notna()
    out.to_csv(RESULTS_DIR / "baseline_predictions_groq.csv", index=False)

    parseable = out.dropna(subset=["baseline_predicted_label"]).copy()
    if parseable.empty:
        raise SystemExit("No parseable Groq predictions; revise the prompt.")

    true = parseable["label"].tolist()
    pred = parseable["baseline_predicted_label"].tolist()
    report = classification_report(true, pred, labels=LABELS, output_dict=True, zero_division=0)
    matrix = confusion_matrix(true, pred, labels=LABELS)

    if EVAL_JSON.exists():
        with EVAL_JSON.open("r", encoding="utf-8") as handle:
            results = json.load(handle)
    else:
        results = {}

    results["baseline"] = {
        "status": "completed",
        "model": "Groq llama-3.3-70b-versatile",
        "prompt": PROMPT,
        "parseable_count": int(out["baseline_parseable"].sum()),
        "total_count": int(len(out)),
        "accuracy": accuracy_score(true, pred),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "labels": LABELS,
    }

    with EVAL_JSON.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("baseline accuracy", results["baseline"]["accuracy"])
    print("wrote", RESULTS_DIR / "baseline_predictions_groq.csv")
    print("updated", EVAL_JSON)


if __name__ == "__main__":
    main()
