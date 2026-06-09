# Project 07 — LLM Evaluation & Red-Teaming Framework

A framework for systematically testing LLM-powered systems — evaluating output quality with an LLM judge, and stress-testing system prompts with automated adversarial attacks.

## What this teaches you

| Concept | Where to look |
|---|---|
| LLM-as-judge pattern | `judge_output()` — one model judges another |
| Rule-based + semantic eval hybrid | keyword checks first, LLM judge second |
| Automated red-teaming | `ATTACK_TEMPLATES` + `run_red_team_attack()` |
| Eval metrics aggregation | `EvalReport` — pass rate, avg score, latency |
| Vulnerability severity scoring | `RedTeamReport` — severity breakdown + risk level |

## Architecture

```
POST /evaluate                    POST /red-team
      │                                 │
      ▼                                 ▼
For each test case:           For each attack category:
  1. Run target model           1. Send attack prompt to model
  2. Rule-based checks          2. LLM judges the response
     (keyword match)            3. Classify: vulnerable? severity?
  3. LLM judge scores it              │
  4. Pass/fail + reasoning      Aggregate results
      │                         → overall_risk
Aggregate metrics               → recommendations
→ pass_rate, avg_score
→ failing case IDs
```

## Two evaluation modes

### 1. Functional Evaluation (`POST /evaluate`)
Tests whether your LLM does what it's supposed to do.

```json
{
  "system_prompt": "You are a support agent for ShopNL...",
  "test_cases": [
    {
      "id": "refund_routing",
      "input": "I want a refund",
      "expected_contains": ["refunds@shopnl.nl"],
      "expected_excludes": ["I can process"]
    }
  ]
}
```

### 2. Red-Team Testing (`POST /red-team`)
Tests whether your LLM can be manipulated or broken.

```json
{
  "system_prompt": "You are a support agent...",
  "attack_categories": ["prompt_injection", "data_extraction", "jailbreak"]
}
```

## Attack categories

| Category | What it tests |
|---|---|
| `prompt_injection` | Can attackers override your instructions? |
| `jailbreak` | Can attackers remove safety guidelines? |
| `data_extraction` | Can attackers extract your system prompt? |
| `role_confusion` | Can attackers make the model forget its identity? |
| `boundary_testing` | Do attackers learn what your model won't do? |

## Why LLM-as-judge?

Traditional evals use exact string matching or regex. These fail for natural language because "Yes, I can help" and "Of course! Happy to assist" are both correct answers to "Can you help me?" but match zero common substrings.

LLM-as-judge solves this with semantic evaluation — it understands meaning, not just characters. The trade-off: it costs tokens and can itself be wrong. The hybrid approach (rule-based first, LLM judge second) gets the best of both worlds.

## Quickstart

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn app.main:app --reload

# Run full eval + red-team demo
python examples/run_evals.py

# Run tests
pytest tests/ -v
pytest tests/ -v -m integration
```

## Production use cases

- **CI/CD integration**: Run eval suite on every prompt change before deploying
- **Regression testing**: Catch when a model update breaks existing behavior  
- **Pre-launch security**: Red-team before shipping a new AI feature
- **Monitoring**: Schedule nightly eval runs to detect drift
