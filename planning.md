# TakeMeter Project 3 Planning

## Community

I chose Hacker News comment threads as the community for this classification task. Hacker News is a good fit because discussion is public, text-heavy, and varied: people explain technical mechanisms, share work experience, argue opinions about products or policies, and ask clarification questions in the same comment sections.

The distinction matters in this community because readers often evaluate comments by what kind of contribution they make. A technical explanation, a first-person field report, a speculative opinion, and a request for clarification are all normal Hacker News comments, but they serve different purposes in the conversation.

## Label Taxonomy

Each example receives exactly one of four labels. The label is chosen by the comment's primary communicative purpose, not by its topic alone.

### technical_explanation

A comment that explains how a technical system, tool, protocol, implementation, performance issue, security issue, or engineering tradeoff works.

Clear examples:

- "The database is slow here because the query cannot use the index after the function call wraps the timestamp column."
- "TLS termination at the load balancer means the backend service only sees plain HTTP unless the proxy forwards the original scheme."

### personal_experience

A comment that mainly reports the author's own lived, work, user, or project experience.

Clear examples:

- "I worked on a similar migration last year, and the hardest part was convincing teams to delete their old dashboards."
- "We tried this library in production for six months; it was fast, but debugging failures took too long."

### opinion_argument

A comment that mainly makes an evaluative claim, criticism, prediction, recommendation, or argument without being primarily an implementation explanation or first-person report.

Clear examples:

- "This product is solving a problem that only exists because the platform vendor refuses to expose sane defaults."
- "The policy sounds efficient on paper, but it will punish small teams while doing very little to stop abuse."

### question_request

A comment whose main purpose is to ask for information, clarification, recommendations, evidence, or help.

Clear examples:

- "How does this compare with SQLite for a small single-user app?"
- "Does anyone know whether the benchmark includes cold starts?"

## Mutual Exclusivity Rules

When a comment seems to fit multiple labels, I will apply these priority rules:

1. If the comment's main purpose is to ask for information, label it `question_request`, even if it contains a short opinion or context sentence.
2. If the comment mainly tells what happened to the author or the author's team, label it `personal_experience`, even if it includes a technical detail.
3. If the comment mainly explains a mechanism or implementation detail in general terms, label it `technical_explanation`.
4. If none of the above dominates and the comment mainly evaluates, recommends, criticizes, predicts, or argues, label it `opinion_argument`.

## Hard Edge Cases

The hardest anticipated boundary is between `technical_explanation` and `opinion_argument`. Hacker News comments often use technical vocabulary while actually making a broad judgment, such as "This architecture is bad because everything is distributed now." My rule is to label a comment `technical_explanation` only when it explains a specific mechanism, cause, or tradeoff that would still be informative without the opinion framing. If the technical words mainly support a judgment without explaining the mechanism, I will use `opinion_argument`.

The second hard boundary is between `personal_experience` and `technical_explanation`. If a comment says "we did X and Y happened," the label is `personal_experience` unless the comment spends most of its substance explaining why X caused Y in a reusable way.

I will keep notes for at least three difficult examples during annotation and document the final decisions in the README.

Final difficult examples documented during annotation:

- A comment asking "what incentive does the rest of the world have to keep their markets open to the US?" was labeled `opinion_argument`, not `question_request`, because the questions were rhetorical and the main purpose was a policy argument.
- A comment about using Pop_OS on an old MacBook was labeled `personal_experience`, not `technical_explanation`, because the technical specs supported a first-person field report.
- A comment about fiber optic HDMI cables ended with "does anyone happen to have recommendations?" and was labeled `question_request` because the final request was the action the comment wanted from the community.

## Data Collection Plan

I will collect public comments from Hacker News using the official Firebase API:

- `https://hacker-news.firebaseio.com/v0/topstories.json`
- `https://hacker-news.firebaseio.com/v0/item/<id>.json`

The dataset will contain at least 200 examples. I will target a balanced dataset of roughly 50 examples per label so that no one label dominates training. If one label is underrepresented after collecting the first pass of comments, I will continue sampling more stories and comments until the underrepresented label has enough examples.

I will save one complete CSV file with these columns:

- `text`: the comment text after HTML removal
- `label`: one of the four string labels
- `notes`: notes for difficult or boundary cases
- `source_url`: the public Hacker News item URL

The notebook or training script will split this single file into train, validation, and test sets using a 70% / 15% / 15% split.

## Evaluation Metrics

I will report accuracy for a simple overall comparison, but accuracy alone is not enough because a model can hide weak behavior on minority classes. I will also report precision, recall, and F1 for each label.

Per-class F1 is the most important metric for this task because each label represents a different type of conversational contribution. A model that identifies opinions well but misses questions or personal experiences would not be useful for a real moderation, search, or summarization tool.

I will include a confusion matrix so I can see which boundaries the model fails to learn, especially `technical_explanation` vs. `opinion_argument` and `personal_experience` vs. `technical_explanation`.

## Definition of Success

For this small 200-example dataset, I would consider the classifier useful if:

- fine-tuned accuracy is at least 0.70 on the test set,
- macro F1 is at least 0.65,
- no class has F1 below 0.50,
- the fine-tuned model beats the zero-shot baseline on the same test split.

For a real community tool, I would want a larger dataset and a higher standard: at least 0.80 macro F1, a tested calibration curve, and review of failure modes by regular Hacker News readers.

## AI Tool Plan

### Label Stress Testing

I will use an AI tool to stress-test the labels by asking it to generate boundary examples between `technical_explanation` and `opinion_argument`, and between `personal_experience` and `technical_explanation`. If the generated examples cannot be labeled consistently using the priority rules above, I will tighten the definitions before labeling the full dataset.

### Annotation Assistance

I will use AI assistance to draft and apply labeling rules, then review the resulting examples against the definitions. Because this is AI-assisted annotation, I will disclose it in the README and document that labels were checked against explicit priority rules rather than accepted blindly.

### Failure Analysis

After evaluation, I will use an AI tool to summarize patterns among wrong predictions, then verify those patterns myself by rereading the misclassified examples and comparing them to the confusion matrix.

## Planned Hyperparameters

The initial plan was to use `distilbert-base-uncased`, a learning rate of `2e-5`, batch size `16`, and `3` epochs, matching the starter notebook defaults. The final run used `6` epochs because validation accuracy was still improving at epoch 3; that change is documented in the README.
