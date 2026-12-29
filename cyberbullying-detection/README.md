# Cyberbullying Detection

> This folder preserves the first version. Visit the **[Cyberbullying Detection repository](https://github.com/pruthviap1/cyberbullying-detection)** for the current code, setup instructions and test runs.

A text-screening experiment for flagging messages that may need a human moderator. It compares word TF-IDF with logistic regression against character TF-IDF with a linear support vector machine.

## Run the example

Open the `cyberbullying-detection` folder in your terminal. Use Python 3.12 in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python app.py --demo
python -m unittest discover -v
```

```bash
python app.py --text "Can you explain your solution?"
python app.py --evaluate
```

The single-message command returns a review decision and a signed distance from the selected cutoff. This margin is not a probability. A message with no known features or a margin within 0.15 of the cutoff goes to review. The program never deletes messages or makes decisions about a person.

## Experiment

The [128 authored examples](examples.tsv) include ordinary comments, disagreements, direct insults and reports of abuse. No personal conversations were collected. The labels describe a single message. Establishing a pattern of bullying requires more context.

| Split | Messages | Use |
| --- | ---: | --- |
| Training | 84 | Fit both vectorizers and models |
| Validation | 20 | Choose a model and cutoff by F1 |
| Test | 24 | Evaluate the fixed choice once |

[The reference run](demo-metrics.json) selected word logistic regression at a decision cutoff of zero. On 24 examples, it flagged 11 of 12 positive cases and made two false-positive errors. Precision was 0.846, recall 0.917 and F1 0.880. These are binary classification results before the additional review rule. The small examples share wording across splits. The numbers cannot establish performance in real communities.

## Learn from errors

See test rows 2, 12 and 24, counting only rows in the test split. The classifier misinterpreted ordinary feedback and praise, and missed an invitation to share an embarrassing image. It has no thread history. Sarcasm, reclaimed language, dialect and quoted insults are particularly difficult cases.

[The pipeline](moderation.py) normalizes Unicode, links and handles, then rejects duplicated normalized messages. To repeat the experiment with authorized data, pass `--data private/examples.tsv` with tab-separated columns `split`, `label` and `text`. Use labels 0 and 1 and keep entire conversation threads and authors in a single split. Review per-group mistakes and privacy safeguards before considering any operational use.
