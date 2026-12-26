# Confidence-gated model cascade

Give it a file of short customer messages; get back an intent label for each one. A free local model answers every message, and only the answers it was unsure of are sent to a stronger, paid model. Messages that neither model can settle are marked for a person. It is aimed at support teams that label a lot of messages and do not want to pay a cloud model, or send it their data, for the easy ones.

## Technique demonstrated

**Post-answer deferral**: let the cheap model answer first, then use its own token probabilities to decide whether to believe it.

```text
message -> [local model]   one call, returns a label and its probability
                |
                v
           [gate]          a real intent AND probability >= threshold?
            |        |
           yes       no -> [escalation model]   LLM_PROVIDER
            |                    |
            v                    v
        accepted      accepted, or needs_review if the call failed,
                      was capped, or named no real intent
```

The threshold is learned from labelled messages, never guessed. In a small test made while designing this agent (not part of the shipped evaluation), 13 of the local model's 25 mistakes came with a stated probability above 0.9, so a hand-picked cut-off of 0.9 would have let half of them through. The probability is good at **ranking** answers and bad at saying how often they are right.

Related work: [FrugalGPT](https://arxiv.org/abs/2305.05176) describes LLM cascades in general, and [RouteLLM](https://arxiv.org/abs/2406.18665) trains a router from preference data to choose between a strong and a weak model. This agent needs no trained router, only a few hundred labelled messages and one comparison.

## Why this technique for this use case

Message labelling is high volume, each message is cheap to get wrong once and expensive to get wrong at scale, and difficulty is uneven: "I lost my card" is easy, "money gone but shop says no" is not. That unevenness is what a cascade exploits. The label is also a short string from a fixed list, so the probability of the whole answer is one number that means something.

It is NOT a good fit when the local model is right almost every time (nothing to escalate), when the paid model is barely better (nothing to gain), or when answers are long free text, where a single probability says little.

Plain Python, no framework: the technique is one comparison between two calls, and a framework would hide that line.

## What it does

`run` reads messages, asks the local model about each one, applies the gate, then escalates only the unsure ones. Every row of the output says which tier answered, why the gate opened, and why a person is needed if one is. `calibrate` learns the threshold for a target accuracy from labelled messages, using local calls only.

The shipped labels and threshold are for 77 banking intents. The threshold was learned for a target of 75% right among the messages kept local, which is also the default for `calibrate`; it kept 42% of the calibration messages local. A higher target keeps fewer, see [`eval/results.md`](eval/results.md). Use your own labels with `--labels`, then run `calibrate`.

Input is `.jsonl` (`{"id": ..., "text": ...}` per line, `id` optional) or `.txt` with one message per line. Other formats are refused, because reading them line by line would send their punctuation to a paid model.

## How to run locally

```bash
ollama pull qwen2.5:7b              # the local tier, always needed outside mock mode
cp .env.example .env                # then add a key, only for a paid second tier
cd agents/20_model_cascade

# Mock: no key, no Ollama, canned answers through the real gate
LLM_PROVIDER=mock uv run python -m agent run examples/messages.jsonl

# Paid second tier (openai, anthropic or gemini)
LLM_PROVIDER=openai uv run python -m agent run examples/messages.jsonl

# Free: a second local model stands in for the paid one
uv run python -m agent run examples/messages.jsonl --provider ollama --model gemma4:e4b

# Nothing leaves the machine; unsure messages are marked for review
uv run python -m agent run examples/messages.jsonl --local-only

# Your own labels and messages: learn a new threshold first
uv run python -m agent calibrate labelled.jsonl --labels my_labels.json --target-accuracy 0.8 --calibration my_calibration.json
uv run python -m agent run inbox.jsonl --labels my_labels.json --calibration my_calibration.json
```

**With `LLM_PROVIDER` unset, unsure messages go to OpenAI, a paid service**, as in most agents here. The run says so, names the model and states the maximum number of calls before it starts. Spending is capped at 200 escalations per run (`--max-escalations`), and failed calls count towards the cap. Escalation stops for the rest of the run after an authentication error, or after three bad results in a row: errors, or replies that name no listed label. Ctrl+C stops escalating at once, saves the answers already received and exits with code 130.

This agent reads the repo's `.env` when run as a script. Variables already set in your shell win.

Second-tier models: `gpt-4.1-mini-2025-04-14`, `claude-sonnet-5` and `gemini-3.5-flash-lite` by default; override with `--model`. The Gemini default differs from `common/llm.py`, whose `gemini-2.5-flash` Google [retired](https://ai.google.dev/gemini-api/docs/deprecations) on 2026-12-01.

**What has actually been run:** the local tier and the Ollama stand-in, live, on 2026-12-26. **No paid model has been run through this agent yet.** The paid paths are covered by tests with scripted replies only.

## Code walkthrough

1. **`agent.py::apply_gate()`**: the pedagogical anchor. A label that is not on the list is never trusted, whatever its probability; otherwise it is one comparison with the threshold.
2. **`agent.py::OllamaTier`**: reads token probabilities and multiplies them into the probability of the whole label. It uses the `openai` SDK directly because `common/llm.py` does not return probabilities. If Ollama sends none, that is an error: treating "unknown" as "confident" would switch the gate off without anyone noticing.
3. **`calibration.py::choose_threshold()`**: the lowest threshold whose accepted answers meet the target. The target applies to a Wilson lower bound, so 9 right out of 9 does not count as 100%. If no threshold qualifies, it says so instead of returning the best of a bad lot.
4. **`calibration.py::check_still_valid()`**: a threshold only means something for the prompt, label list and model it was learned with. The file stores all three; a changed prompt or list is refused.
5. **`agent.py::route_batch()`**: two passes. The local model handles every message before the first escalation, so if it dies halfway nothing has been spent, and two local models do not keep evicting each other from GPU memory.
6. **`agent.py::Escalator`**: R5 lives here and in `_ask_local()`. A rate limit, bad key, outage or unusable reply on the paid tier marks rows `needs_review` and never fails the batch. A dead local tier stops the run and prints the rows already finished. Unreadable messages are flagged without asking a model.
7. **`agent.py::escalation_cost()`**: a model missing from `common/pricing.py` reports an unknown cost, never zero.
8. **`eval/run_eval.py`**: the four-way comparison below. It replays saved answers through the real `route_batch()`.

## When to use / when NOT to use

**Use when:**

- You classify many short messages into a fixed set of labels.
- A local model gets a useful share right, and a paid one does clearly better.
- You have a few hundred labelled examples, or can make them.

**Do NOT use when:**

- You need the highest accuracy and volume is low: send everything to the best model.
- No message may leave your network and nobody can review the leftovers.
- You already have many labelled examples per class. Try a small embedding model with nearest-neighbour lookup first. In a design-time test on 300 other messages from this dataset (not shipped here), lookup over 10 examples per intent got 93% right with no language model at all, well above the cascade measured below. (The dataset is public, so the embedding model may have seen it.)

## Where this fails

- **Confident mistakes pass.** In the evaluation the gate kept 149 of 300 messages local and 29 of them were wrong. No threshold catches a model that is wrong and sure.
- **Strict targets are expensive.** Asking for 85% on accepted answers kept only 16% of messages local; 90% was not reachable at all with this local model. See the table in [`eval/results.md`](eval/results.md).
- **The target covers accepted local answers only.** It says nothing about the escalated ones, which are as good as the second model.
- **The threshold ages.** New products and new kinds of messages change the picture. A warning appears when the escalation rate moves far from the calibrated one, but a gradual drift in accuracy at a steady rate goes unnoticed. Re-label a sample now and then.
- **A re-pulled model looks the same.** The file stores the model's name, not its weights. Recalibrate after updating an Ollama model.
- **A sender can influence their own label.** Message text goes into the prompt. The worst outcome is a wrong label from the fixed list, so do not attach irreversible actions to a label.
- **Not every local model works.** `gemma3:1b` gave the same answer to all 36 messages in a small design-time test. Local models that think before answering run out of the short reply limit, so nearly everything is escalated.
- **The "95% confidence" is approximate.** `calibrate` picks the lowest threshold that qualifies out of many, which makes the bound slightly optimistic.
- **A hanging provider is slow to give up.** The cap counts calls made by this agent; the provider's own library may retry each one and wait minutes before failing. A request that times out may still be billed without showing in the reported cost.

## Accuracy

Measured 2026-12-26 on 300 held-out test messages from [Banking77](https://arxiv.org/abs/2003.04807) (77 intents). **The second tier was a free local stand-in, `gemma4:e4b`, not a paid model.** Read this as evidence about the gate, not about what a paid cascade achieves.

| System | Right | 95% interval | Sent to second model |
|---|---|---|---|
| Local only (`qwen2.5:7b`) | 61.7% | 56% to 67% | 0% |
| Second model only (stand-in) | 67.0% | 61% to 72% | 100% |
| Random escalation at the same rate | 64.4% | average | 50% |
| **Cascade** | **68.7%** | 63% to 74% | 50% |

Random escalation is the baseline that matters: sending any messages to a better model helps, so the gate has to beat blind choice. It does, by 4.3 points (95% interval 1.6 to 7.1). Repeated runs gave between 4.3 and 5.3, because local models change a few replies from run to run even at temperature 0.

The cascade is even slightly ahead of using the stand-in for everything, because the two models make different mistakes, but those intervals overlap. Do not expect that with a much stronger second model: there, a cascade trades a little accuracy for a lower bill.

As a price guide only, prompts of this length at the `gpt-4.1-mini-2025-04-14` rate in `common/pricing.py` come to about $0.25 per 1,000 escalated messages.

To measure a paid model: `uv run python eval/run_eval.py --provider openai` (300 calls, answers are saved so re-runs are free). A paid provider is used only when named on the command line. Data source, licence and caveats: [`eval/README.md`](eval/README.md).
