# Cascade evaluation

**The second tier here is a free local stand-in (`gemma4:e4b`), not a paid model.** These numbers show that the machinery works and how well the gate picks messages. They do not show what the cascade achieves with a paid model.

Price guide only: at the `gpt-4.1-mini-2025-04-14` rate in `common/pricing.py`, prompts of this length would cost about $0.25 per 1,000 escalated messages, so about $0.12 per 1,000 messages at this escalation rate. Token counts come from the stand-in's tokenizer.

- Messages: 300 held-out Banking77 test messages, 77 intents
- Local model: `qwen2.5:7b`; second model: `gemma4:e4b` (ollama)
- Threshold: 0.9967, learned on 300 separate messages (target 75%)

| System | Right | 95% interval | Sent to second model | Cost per 1,000 |
|---|---|---|---|---|
| Local only | 185/300 (61.7%) | 56% to 67% | 0% | $0.000 |
| Second model only | 201/300 (67.0%) | 61% to 72% | 100% | $0.000 |
| Random escalation, same rate | 64.4% on average | - | 50% | $0.000 |
| **Cascade** | 206/300 (68.7%) | 63% to 74% | 50% | $0.000 |

Cascade minus random escalation: +4.3 points (95% interval +1.6 to +7.1).

Kept local: 149 messages, 120 right (81%).

## What a stricter target costs (calibration messages)

| Target | Threshold | Kept local | Right among kept |
|---|---|---|---|
| 70% | 0.9889 | 57% | 130/171 |
| 75% | 0.9967 | 42% | 104/127 |
| 80% | 0.9990 | 31% | 80/92 |
| 85% | 0.9995 | 16% | 44/47 |
| 90% | not reachable | - | - |
