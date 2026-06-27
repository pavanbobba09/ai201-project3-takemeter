#!/usr/bin/env python3
"""Generate a narrated slide-style demo video from saved results."""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DEMO_DIR = ROOT / "demo"
VIDEO_NO_AUDIO = DEMO_DIR / "takemeter_demo_no_audio.mp4"
VIDEO_OUT = DEMO_DIR / "takemeter_demo.mp4"
AUDIO_OUT = DEMO_DIR / "takemeter_demo.aiff"
NARRATION_OUT = DEMO_DIR / "demo_narration.txt"

W, H = 1280, 720
FPS = 1
SECONDS_PER_SLIDE = 22


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


TITLE = font(42, bold=True)
HEAD = font(30, bold=True)
BODY = font(24)
SMALL = font(19)
MONO = font(18)


def wrap(text: str, width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        lines.extend(textwrap.wrap(paragraph, width=width))
    return lines


def draw_slide(title: str, bullets: list[str], footer: str = "") -> Image.Image:
    img = Image.new("RGB", (W, H), (248, 249, 251))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 86], fill=(23, 31, 42))
    draw.text((54, 26), title, font=TITLE, fill="white")
    y = 130
    for bullet in bullets:
        if bullet.startswith("POST:"):
            text = bullet.removeprefix("POST:").strip()
            draw.rounded_rectangle([58, y - 12, W - 58, y + 155], radius=8, fill=(255, 255, 255), outline=(205, 210, 218))
            ty = y + 8
            for line in wrap(text, 95)[:6]:
                draw.text((82, ty), line, font=SMALL, fill=(39, 45, 55))
                ty += 25
            y += 188
        elif bullet.startswith("METRIC:"):
            draw.text((74, y), bullet.removeprefix("METRIC:"), font=HEAD, fill=(17, 94, 89))
            y += 48
        else:
            for idx, line in enumerate(wrap(bullet, 88)):
                prefix = "- " if idx == 0 else "  "
                draw.text((74, y), prefix + line, font=BODY, fill=(32, 39, 50))
                y += 34
            y += 10
    if footer:
        draw.text((54, H - 48), footer, font=SMALL, fill=(86, 96, 110))
    return img


def short_text(text: str, limit: int = 520) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "..."


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads((RESULTS_DIR / "evaluation_results.json").read_text())
    preds = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    correct = preds[preds["correct"] == True].copy()
    wrong = preds[preds["correct"] == False].copy()

    sample_rows = [
        correct[correct["true_label"] == "question_request"].head(1),
        correct[correct["true_label"] == "technical_explanation"].head(1),
        correct[correct["true_label"] == "personal_experience"].head(1),
        wrong.head(1),
        wrong.tail(1),
    ]
    samples = pd.concat(sample_rows).drop_duplicates().head(5)

    report = results["fine_tuned"]["classification_report"]
    matrix = results["fine_tuned"]["confusion_matrix"]

    slides: list[Image.Image] = []
    slides.append(
        draw_slide(
            "TakeMeter Demo",
            [
                "Community: public Hacker News comment threads.",
                "Task: classify a comment by its main contribution to the conversation.",
                "Fine-tuned model: distilbert-base-uncased with a four-label classification head.",
                "Dataset: 200 public comments, balanced across four labels.",
            ],
            "AI201 Project 3",
        )
    )
    slides.append(
        draw_slide(
            "Label Taxonomy",
            [
                "technical_explanation: explains a technical system, implementation detail, performance issue, security issue, or engineering tradeoff.",
                "personal_experience: reports the author's own work, user, project, or lived experience.",
                "opinion_argument: makes an evaluative claim, criticism, prediction, recommendation, or argument.",
                "question_request: asks for information, clarification, recommendations, evidence, or help.",
            ],
        )
    )
    slides.append(
        draw_slide(
            "Dataset And Training",
            [
                "Source: Hacker News Firebase API and public item URLs.",
                "Label distribution: 50 examples per label.",
                "Split: 140 train, 30 validation, 30 test.",
                "Hyperparameter decision: increased from the starter 3 epochs to 6 epochs because validation accuracy was still improving at epoch 3.",
            ],
        )
    )
    slides.append(
        draw_slide(
            "Evaluation Summary",
            [
                f"METRIC:Fine-tuned accuracy: {results['fine_tuned']['accuracy']:.3f}",
                f"Macro F1: {report['macro avg']['f1-score']:.3f}",
                "Best class: question_request, F1 0.941.",
                "Weakest class: opinion_argument, F1 0.533.",
                "Groq zero-shot baseline is ready to run, but was not executed locally because GROQ_API_KEY was unavailable.",
            ],
        )
    )
    slides.append(
        draw_slide(
            "Confusion Matrix",
            [
                "Rows are true labels; columns are predicted labels.",
                f"opinion_argument: {matrix[0]}",
                f"personal_experience: {matrix[1]}",
                f"question_request: {matrix[2]}",
                f"technical_explanation: {matrix[3]}",
                "Most errors involved opinion_argument being pulled toward question_request, personal_experience, or technical_explanation.",
            ],
        )
    )

    for idx, row in enumerate(samples.itertuples(index=False), start=1):
        slides.append(
            draw_slide(
                f"Sample Classification {idx}",
                [
                    f"True label: {row.true_label}",
                    f"Predicted label: {row.predicted_label}",
                    f"Confidence: {row.confidence:.3f}",
                    f"Correct: {'yes' if row.correct else 'no'}",
                    "POST:" + short_text(row.text),
                ],
            )
        )

    slides.append(
        draw_slide(
            "Correct Prediction",
            [
                "The model correctly identified a direct request as question_request.",
                "That is reasonable because the comment asks for guidance and uses question structure rather than mainly reporting an experience or making a technical explanation.",
            ],
        )
    )
    slides.append(
        draw_slide(
            "Incorrect Prediction",
            [
                "One opinion_argument was predicted as question_request.",
                "The mistake makes sense: the comment used several rhetorical questions, but its real purpose was to argue for a policy response.",
                "This shows the model learned question marks and question phrasing more strongly than the deeper distinction between asking and arguing.",
            ],
        )
    )
    slides.append(
        draw_slide(
            "Takeaway",
            [
                "The model learned strong surface signals for questions and many technical comments.",
                "It struggled most with opinion_argument because HN opinions often contain first-person anecdotes, technical vocabulary, and rhetorical questions.",
                "The next improvement would be more boundary examples, especially opinions written as questions and personal stories that contain technical details.",
            ],
        )
    )

    narration = """
    This demo presents the TakeMeter classifier for Hacker News comments. The task is to classify a comment by the kind of contribution it makes to the conversation.
    The four labels are technical explanation, personal experience, opinion argument, and question request. The labels are mutually exclusive because the final decision is based on the comment's primary purpose.
    Technical explanation is used when the comment is mainly explaining a system, implementation, performance issue, security issue, or engineering tradeoff. Personal experience is used when the comment is mainly about what the author or the author's team actually did or saw. Opinion argument is used when the comment is mainly evaluating, recommending, criticizing, predicting, or arguing. Question request is used when the comment is mainly asking for help, evidence, clarification, or a recommendation.
    The dataset contains two hundred public Hacker News comments collected from the Firebase API. It is balanced with fifty comments per label, then split into one hundred forty training examples, thirty validation examples, and thirty test examples.
    I used priority rules for ambiguous cases. A real question wins over a short opinion. A first person field report wins over incidental technical detail. A concrete technical mechanism wins over a broad opinion. Everything else that mainly evaluates or argues becomes opinion argument.
    I fine tuned distilbert base uncased. The starter setting used three epochs, but validation accuracy was still improving after epoch three, so I changed the final run to six epochs while keeping the learning rate at two e minus five and batch size sixteen.
    On the locked test set, the fine tuned model reached about seventy seven percent accuracy and a macro F one of about seventy six percent. Question requests were the strongest class. Opinion arguments were the weakest class.
    The confusion matrix shows why. Opinion comments are often phrased as questions, stories, or technical claims, so they are pulled into the other labels. By contrast, direct question requests are usually easy for the model.
    The sample classifications show the model output and confidence for five posts. One correct prediction is the direct request classified as question request. That prediction is reasonable because the comment is asking for guidance, not explaining a system or reporting a personal experience.
    Another correct prediction is a technical comment classified as technical explanation. The content includes engineering terminology and a concrete discussion of code or system behavior, so the prediction matches the taxonomy. A correct personal experience example is grounded in the author's own use or work history, which is exactly the signal that label is supposed to capture.
    One incorrect prediction is an opinion argument classified as a question request. The model saw several question marks and treated them as the main signal, but the actual purpose of the comment was to argue for a policy response.
    A second failure mode is opinion argument being predicted as technical explanation. That happens when a comment contains words like model, code, open weights, hardware, or security, but uses those words to make a judgment rather than to explain a mechanism. This boundary is the most important one to improve.
    A third failure mode is personal experience being predicted as opinion argument. This happens when a first person comment includes a recommendation or judgment. The training data needs more examples where a post reports direct experience and then ends with an opinion, so the model learns that the story is still the primary purpose.
    Overall, the model learned useful surface cues and some real category structure, but it did not fully learn the intended pragmatic boundary between asking a question and using questions rhetorically to make an argument.
    If I continued the project, I would collect more boundary examples, especially rhetorical questions, technical sounding opinions, and first person comments that mix experience with advice. I would also ask a second annotator to label a subset and compute agreement, because this taxonomy depends on judging the main purpose of a comment.
    The required Groq zero shot baseline script and prompt are included, but the baseline was not run in this local environment because no Groq API key was available.
    To finish the baseline, set the environment variable G R O Q underscore A P I underscore K E Y and run the included Groq baseline script. It uses llama three point three seventy b versatile, asks for one label only, and writes baseline predictions and metrics back into the evaluation results file.
    The repository also includes the saved model, the full labeled CSV, the split files, the prediction CSV, the confusion matrix image, the training script, an inference script, and this demo video. The README contains the final report, including the taxonomy, metrics, wrong predictions, reflection, spec reflection, and AI usage disclosure.
    """
    NARRATION_OUT.write_text(" ".join(narration.split()), encoding="utf-8")

    with imageio.get_writer(VIDEO_NO_AUDIO, fps=FPS, codec="libx264", quality=8) as writer:
        for slide in slides:
            frame = np.array(slide)
            for _ in range(SECONDS_PER_SLIDE * FPS):
                writer.append_data(frame)

    subprocess.run(["say", "-r", "115", "-o", str(AUDIO_OUT), "-f", str(NARRATION_OUT)], check=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(VIDEO_NO_AUDIO),
            "-i",
            str(AUDIO_OUT),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(VIDEO_OUT),
        ],
        check=True,
    )
    print("wrote", VIDEO_OUT)
    print("wrote", NARRATION_OUT)


if __name__ == "__main__":
    main()
