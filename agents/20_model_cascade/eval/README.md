# Evaluation data and method

## Data

`calibration.jsonl` (300 messages from the training split) and `test.jsonl` (300 from the test split) are random samples of **Banking77** by PolyAI, published at [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: sampled, whitespace collapsed, converted to JSON Lines. `../labels.json` is the dataset's list of 77 intents.

> Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), 2020.

No message appears in both files, ignoring case and punctuation. Messages used while the agent was being designed were left out of both.

## Method

The threshold is learned on `calibration.jsonl` alone, and the default target accuracy was chosen from those messages before any test result was seen. `run_eval.py` then compares four systems on the same test messages. "Random escalation" is the exact average over every way of picking the same number of messages, not one lucky draw. The interval on the cascade's gain resamples whole messages, so the systems stay paired. A message nobody could label counts as wrong.

Model answers are saved in `cache/` (not in git), so re-running is free and an interrupted run resumes. If any escalation fails, no table is written.

## Caveats

- Banking77 has been public since 2020, so any of these models may have seen it. Expect lower numbers on private messages.
- The dataset contains known label errors ([Label Errors in BANKING77](https://aclanthology.org/2022.insights-1.19/)), so no system can reach 100%.
- 300 messages give intervals of about 5 points either way.
