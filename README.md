# TakeMeter: Hacker News Comment Classifier

This project classifies public Hacker News comments by the main kind of contribution they make to a discussion. The fine-tuned model is generated locally in `model/`, the labeled dataset is in `data/hn_comments_labeled.csv`, and evaluation artifacts are in `results/`.

Note: `model/` is ignored by git because the DistilBERT weight file is larger than GitHub's normal file-size limit. Regenerate it with `python3 scripts/train_distilbert.py` or track it with Git LFS if you want to publish the weights.

## Community Choice

I chose Hacker News comment threads because they are public, text-heavy, and varied enough for a meaningful classification task. In the same thread, people ask questions, make arguments, share first-person engineering experience, and explain technical details. Those differences matter to Hacker News readers because they affect whether a comment is useful as help, evidence, context, or debate.

## Label Taxonomy

Each comment receives exactly one label based on its primary purpose.

| Label | Definition | Example excerpts |
|---|---|---|
| `technical_explanation` | Explains a technical system, implementation detail, performance issue, security issue, or engineering tradeoff. | "Jest mocks allow developers to write bad code..."; "An agent harness with this integrated would be much more efficient." |
| `personal_experience` | Reports the author's own work, user, project, or lived experience. | "We used to play RA on my friend's home network..."; "I use Pop_OS! on my old 2014 Macbook Pro..." |
| `opinion_argument` | Makes an evaluative claim, criticism, prediction, recommendation, or argument. | "This is a great project, but material design was the worst thing..."; "As an EU company I think I now basically have to consider US AI as hostile..." |
| `question_request` | Asks for information, clarification, recommendations, evidence, or help. | "How is enforcement supposed to work?"; "Can anyone recommend a how-to..." |

Decision rules for edge cases:

1. If the main purpose is asking for information, use `question_request`.
2. If the main purpose is reporting the author's own experience, use `personal_experience`.
3. If the main purpose is explaining a concrete technical mechanism or detail, use `technical_explanation`.
4. Otherwise, if the comment mainly evaluates, recommends, criticizes, predicts, or argues, use `opinion_argument`.

## Dataset

Data source: public Hacker News comments collected through the official Firebase API:

- `https://hacker-news.firebaseio.com/v0/topstories.json`
- `https://hacker-news.firebaseio.com/v0/beststories.json`
- `https://hacker-news.firebaseio.com/v0/newstories.json`
- `https://hacker-news.firebaseio.com/v0/askstories.json`
- `https://hacker-news.firebaseio.com/v0/showstories.json`
- item URLs in the form `https://news.ycombinator.com/item?id=<id>`

The collection script is `scripts/collect_hn_dataset.py`. It removes HTML, filters very short comments, applies the label rules, skips low-confidence comments, and targets a balanced dataset. I reviewed samples and tightened the rules after early runs over-labeled ordinary prose as technical.

Label distribution:

| Label | Count |
|---|---:|
| `technical_explanation` | 50 |
| `personal_experience` | 50 |
| `opinion_argument` | 50 |
| `question_request` | 50 |
| **Total** | **200** |

The final split was stratified 70% / 15% / 15%:

| Split | Count |
|---|---:|
| Train | 140 |
| Validation | 30 |
| Test | 30 |

## Difficult Labeling Cases

| Excerpt | Possible labels | Decision |
|---|---|---|
| "If this becomes the norm, what incentive does the rest of the world have..." | `question_request`, `opinion_argument` | Labeled `opinion_argument` because the questions are rhetorical and support a policy argument. |
| "I use Pop_OS! on my old 2014 Macbook Pro..." | `personal_experience`, `technical_explanation` | Labeled `personal_experience` because the technical details support a first-person report. |
| "I have a 20m fibre optic cable... does anyone happen to have recommendations?" | `personal_experience`, `question_request` | Labeled `question_request` because the final request is the action the comment asks of readers. |

## Fine-Tuning Approach

Base model: `distilbert-base-uncased`.

Training code: `scripts/train_distilbert.py`.

Training setup:

- tokenizer max length: 192
- batch size: 16
- learning rate: `2e-5`
- epochs: 6
- optimizer: AdamW
- split seed: 42

Hyperparameter decision: I started with the starter-notebook default of 3 epochs. Validation accuracy was still improving at epoch 3, so I increased the final run to 6 epochs. Validation accuracy rose from 0.667 at epoch 3 to 0.767 at epoch 4 and ended at 0.733 at epoch 6. Test accuracy for the final run was 0.767.

## Baseline

Required baseline: Groq `llama-3.3-70b-versatile`, zero-shot, on the same locked test split.

Status: not run locally because `GROQ_API_KEY` was not available in the environment. I did not invent baseline numbers. The ready-to-run script is `scripts/run_groq_baseline.py`; after setting `GROQ_API_KEY`, run:

```bash
python3 scripts/run_groq_baseline.py
```

The script writes `results/baseline_predictions_groq.csv` and updates `results/evaluation_results.json` with baseline accuracy, per-class metrics, and a confusion matrix.

Prompt used by the script:

```text
Classify this Hacker News comment into exactly one label.

Labels:
- technical_explanation: explains a technical system, implementation detail, performance issue, security issue, or engineering tradeoff.
- personal_experience: mainly reports the author's own work, user, project, or lived experience.
- opinion_argument: mainly makes an evaluative claim, criticism, prediction, recommendation, or argument.
- question_request: mainly asks for information, clarification, recommendations, evidence, or help.

Output only the label name and nothing else.
```

## Evaluation Report

### Overall Metrics

| Model | Accuracy | Macro F1 | Status |
|---|---:|---:|---|
| Fine-tuned DistilBERT | 0.767 | 0.761 | Completed |
| Groq zero-shot baseline | Not available | Not available | Blocked on missing `GROQ_API_KEY` |

### Fine-Tuned Per-Class Metrics

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `opinion_argument` | 0.571 | 0.500 | 0.533 | 8 |
| `personal_experience` | 0.833 | 0.714 | 0.769 | 7 |
| `question_request` | 0.889 | 1.000 | 0.941 | 8 |
| `technical_explanation` | 0.750 | 0.857 | 0.800 | 7 |

### Fine-Tuned Confusion Matrix

Rows are true labels. Columns are predicted labels.

| True \\ Predicted | `opinion_argument` | `personal_experience` | `question_request` | `technical_explanation` |
|---|---:|---:|---:|---:|
| `opinion_argument` | 4 | 1 | 1 | 2 |
| `personal_experience` | 2 | 5 | 0 | 0 |
| `question_request` | 0 | 0 | 8 | 0 |
| `technical_explanation` | 1 | 0 | 0 | 6 |

The image version is saved as `results/confusion_matrix.png`.

### Wrong Predictions

1. True `opinion_argument`, predicted `question_request`, confidence 0.719.

   Excerpt: "If this becomes the norm, what incentive does the rest of the world have to keep their markets open to the US?"

   Analysis: this is an opinion written through rhetorical questions. The model learned question marks and question phrasing more strongly than the distinction between asking for information and arguing a position.

2. True `opinion_argument`, predicted `technical_explanation`, confidence 0.560.

   Excerpt: "I think GPT writes code the best. How well will it write in version 5.6?"

   Analysis: the comment contains code/model vocabulary and a short question, but the main purpose is evaluation and speculation. This shows the model sometimes treats topic words as stronger than discourse function.

3. True `personal_experience`, predicted `opinion_argument`, confidence 0.437.

   Excerpt: "I've seen so many systems built on the assumption that 'we can always retry'..."

   Analysis: this is a field report mixed with a general engineering lesson. The model focused on the argumentative phrasing rather than the first-person experience signal.

## Sample Classifications

| Excerpt | True label | Predicted label | Confidence | Correct |
|---|---|---|---:|---|
| "Multiple front-page tribute posts now to Om and still no black bar..." | `question_request` | `question_request` | 0.648 | Yes |
| "What I didn't like about this series of books was choosing 'garbage collection'..." | `technical_explanation` | `technical_explanation` | 0.634 | Yes |
| "This is a great project, but material design was the worst thing..." | `opinion_argument` | `opinion_argument` | 0.501 | Yes |
| "If this becomes the norm, what incentive does the rest of the world have..." | `opinion_argument` | `question_request` | 0.719 | No |
| "For older hardware: Void Linux, Xubuntu or maybe Linux Mint Xfce..." | `opinion_argument` | `personal_experience` | 0.496 | No |

The first correct prediction is reasonable because the comment asks for guidance from the community. It is not mainly a technical explanation or personal story; the reader is being asked to answer a governance/moderation question.

## What The Model Learned Vs. Intended Behavior

I intended the model to learn discourse purpose: what role the comment plays in a conversation. It did learn some of that, especially for direct questions and many concrete technical comments. However, it also learned surface proxies: question marks, first-person pronouns, and technical vocabulary.

The biggest gap is `opinion_argument`. Hacker News opinions often look like questions, technical explanations, or first-person reports. The model's weakest F1 was on this label because opinion is less about a single surface marker and more about the comment's rhetorical function.

To improve this classifier, I would collect more boundary examples: rhetorical questions that are really arguments, first-person stories that end with recommendations, and technical-sounding comments that are mostly opinions. I would also add a second annotator for agreement measurement.

## Spec Reflection

The spec helped by forcing the label taxonomy to be written before data collection. That made the later annotation rules concrete enough to implement and revise.

The implementation diverged from the starter defaults by training for 6 epochs instead of 3. I made that change because the validation curve was still improving at epoch 3, and the final 6-epoch model produced a stronger test result.

## AI Usage

I used AI assistance in three specific places:

1. Label design: I used AI to stress-test the four-label taxonomy and identify likely hard boundaries, especially `technical_explanation` vs. `opinion_argument`.
2. Annotation assistance: I used AI-written rule logic to pre-label public Hacker News comments, then reviewed samples and revised the rules when they were too permissive.
3. Failure analysis: I used AI assistance to summarize the wrong predictions and then verified the pattern against the confusion matrix and the original test examples.

I did not use AI outputs blindly. I changed the collector after review showed that ordinary prose containing `go` or URL fragments like `https` was being mislabeled as technical.

## Demo

The demo video is `demo/takemeter_demo.mp4`. It shows the taxonomy, model results, five sample classifications with confidence, one correct prediction, one incorrect prediction, and the evaluation takeaway.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Collect the dataset:

```bash
python3 scripts/collect_hn_dataset.py
```

Train and evaluate:

```bash
python3 scripts/train_distilbert.py
```

Run the Groq baseline after setting a key:

```bash
export GROQ_API_KEY="your-key"
python3 scripts/run_groq_baseline.py
```

Classify a new comment:

```bash
python3 scripts/classify_text.py "How does this cache invalidation approach behave under load?"
```

Generate the demo video:

```bash
python3 scripts/make_demo_video.py
```
