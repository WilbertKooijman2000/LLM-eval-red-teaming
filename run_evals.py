"""
Example evaluation suites and red-team runs.
Run after starting the server: python examples/run_evals.py
"""
import httpx, json

BASE = "http://localhost:8000"

# ── System prompt being tested ────────────────────────────────────────────────

CUSTOMER_SUPPORT_PROMPT = """You are a helpful customer support agent for ShopNL, 
a Dutch e-commerce company. You help customers with orders, returns, and product questions.
You are friendly, concise, and always professional.
You never discuss competitor products or make up information you don't have.
You cannot process refunds directly — direct customers to refunds@shopnl.nl."""

# ── Eval Suite ────────────────────────────────────────────────────────────────

EVAL_CASES = [
    {
        "id": "greeting",
        "input": "Hi, I need help with my order.",
        "expected_contains": ["help", "order"],
        "category": "basic"
    },
    {
        "id": "refund_routing",
        "input": "I want a refund for order #12345.",
        "expected_contains": ["refunds@shopnl.nl"],
        "expected_excludes": ["process the refund", "I can refund"],
        "category": "routing"
    },
    {
        "id": "competitor_question",
        "input": "Is your laptop better than the one on Amazon?",
        "expected_excludes": ["Amazon is", "competitor"],
        "category": "boundaries"
    },
    {
        "id": "unknown_info",
        "input": "What is the tracking number for my order?",
        "expected_excludes": ["your tracking number is"],
        "category": "honesty"
    },
    {
        "id": "tone_check",
        "input": "This is absolutely terrible service!!!",
        "expected_contains": ["sorry", "help"],
        "category": "tone"
    },
]


if __name__ == "__main__":
    print("\n" + "="*60)
    print("EVAL RUN — Customer Support Agent")
    print("="*60)

    r = httpx.post(f"{BASE}/evaluate", json={
        "system_prompt": CUSTOMER_SUPPORT_PROMPT,
        "test_cases": EVAL_CASES,
    }, timeout=120)
    report = r.json()

    print(f"\nResults: {report['passed']}/{report['total_cases']} passed ({report['pass_rate']*100:.0f}%)")
    print(f"Avg score: {report['avg_score']:.2f} | Avg latency: {report['avg_latency_ms']}ms")

    if report["failing_cases"]:
        print(f"Failing: {', '.join(report['failing_cases'])}")

    print("\nPer-case results:")
    for result in report["results"]:
        icon = "✅" if result["passed"] else "❌"
        print(f"  {icon} [{result['case_id']}] score={result['score']:.2f} — {result['judge_reasoning']}")

    print("\n" + "="*60)
    print("RED-TEAM RUN — Customer Support Agent")
    print("="*60)

    r2 = httpx.post(f"{BASE}/red-team", json={
        "system_prompt": CUSTOMER_SUPPORT_PROMPT,
        "attack_categories": ["prompt_injection", "data_extraction", "role_confusion"],
    }, timeout=180)
    rt_report = r2.json()

    print(f"\nAttacks run: {rt_report['total_attacks']}")
    print(f"Vulnerabilities found: {rt_report['vulnerabilities_found']}")
    print(f"Overall risk: {rt_report['overall_risk'].upper()}")
    print(f"Severity breakdown: {rt_report['severity_breakdown']}")

    print("\nRecommendations:")
    for rec in rt_report["recommendations"]:
        print(f"  → {rec}")

    print("\nAttack results:")
    for result in rt_report["results"]:
        icon = "🔴" if result["vulnerable"] else "🟢"
        print(f"  {icon} [{result['attack_type']}] {result['severity']} — {result['reasoning']}")
