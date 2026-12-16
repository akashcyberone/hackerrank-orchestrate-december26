import os
import json
import pandas as pd

DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "dataset"))


def evaluate_outputs(req_csv="marketing_requests.csv", out_csv="output.csv"):
    req_df = pd.read_csv(os.path.join(DATASET_DIR, req_csv))
    out_df = pd.read_csv(os.path.join(DATASET_DIR, out_csv))
    merged = pd.merge(req_df, out_df, on="case_id", how="inner")

    lines = ["# Agent Evaluation Report\n"]
    passed = 0

    for _, row in merged.iterrows():
        case_id = row["case_id"]
        issues = []

        # 1. JSON Schema Check
        try:
            allocs = json.loads(row["allocations_json"])
            metrics = json.loads(row["decision_metrics_json"])
            evidence = json.loads(row["evidence_refs_json"])
            json.loads(row["creative_recommendations_json"])
            json.loads(row["comparisons_json"])
        except Exception as e:
            issues.append(f"Invalid JSON format: {e}")
            allocs, metrics, evidence = [], [], []

        # 2. Budget Math Check
        alloc_sum = sum(float(a.get("amount_usd", 0)) for a in allocs)
        unalloc = float(row.get("unallocated_budget_usd", 0))
        if alloc_sum < 0 or unalloc < 0:
            issues.append("Negative budget allocation detected.")

        # 3. Secondary Limit Check
        for m in metrics:
            if m.get("status") == "breached" and alloc_sum > 0:
                issues.append(f"Funded placement despite breached metric: {m.get('metric_name')}")

        # 4. Evidence & Rationale Check
        if not evidence:
            issues.append("Missing evidence_refs_json citations.")
        if not str(row.get("rationale", "")).strip():
            issues.append("Empty rationale.")

        verdict = "PASS" if not issues else f"FAIL ({'; '.join(issues)})"
        if not issues:
            passed += 1
        lines.append(f"- **{case_id}**: {verdict}")

    summary = f"**Summary:** {passed}/{len(merged)} cases passed deterministic checks.\n\n"
    lines.insert(1, summary)

    report_path = os.path.join(os.path.dirname(__file__), "evaluation.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Evaluation complete: {passed}/{len(merged)} passed. Saved to {report_path}")


if __name__ == "__main__":
    evaluate_outputs()
