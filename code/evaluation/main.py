import os
import json
import pandas as pd
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from tools import read_campaign_brief, query_all_sqlite_records, inspect_creative_media, DATASET_DIR


# --- Structured Output Schema matching output.csv ---
class AllocationItem(BaseModel):
    ad_id: str
    scope_id: str
    amount_usd: float


class DecisionMetricItem(BaseModel):
    metric_name: str
    value: float
    limit: float | None = None
    status: str  # e.g., "within_limit", "breached", "pending"


class CreativeRecItem(BaseModel):
    action: str  # "keep", "edit", "create", "test"
    ad_id: str | None = None
    element: str
    evidence: str


class ComparisonItem(BaseModel):
    arm_a: str
    arm_b: str
    changed_variable: str
    fixed_variables: str
    finding_or_test_plan: str


class EvidenceRefItem(BaseModel):
    source_id: str
    supports: str


class CampaignPlan(BaseModel):
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str


def load_few_shot_examples() -> str:
    guide_path = os.path.join(DATASET_DIR, "output_json.md")
    sample_out_path = os.path.join(DATASET_DIR, "sample_output.csv")
    guide = open(guide_path, encoding="utf-8").read() if os.path.exists(guide_path) else ""
    sample_rows = ""
    if os.path.exists(sample_out_path):
        df_s = pd.read_csv(sample_out_path).head(2)
        sample_rows = df_s.to_json(orient="records", indent=2)
    return f"JSON Field Guide:\n{guide}\n\nWorked Sample Output Examples:\n{sample_rows}"


def run_agent(input_csv="marketing_requests.csv", output_csv="output.csv", limit=None):
    client = genai.Client()  # Requires GEMINI_API_KEY in environment
    req_path = os.path.join(DATASET_DIR, input_csv)
    out_path = os.path.join(DATASET_DIR, output_csv)

    df = pd.read_csv(req_path)
    if limit:
        df = df.head(limit)

    few_shot_context = load_few_shot_examples()
    results = []
    total_in_tokens = 0
    total_out_tokens = 0

    for idx, row in df.iterrows():
        case_id = str(row.get("case_id", ""))
        campaign_id = str(row.get("campaign_id", ""))
        as_of = str(row.get("as_of", ""))
        request_text = json.dumps(row.to_dict(), default=str)

        brief_text = read_campaign_brief(campaign_id)
        db_records = query_all_sqlite_records(case_id, campaign_id, as_of)

        # Extract media paths from ads table if available
        media_paths = []
        for tbl_rows in db_records.get("ads", {}).values():
            for r in tbl_rows:
                for k, v in r.items():
                    if "media" in k or "path" in k or "file" in k:
                        if isinstance(v, str) and v.strip():
                            media_paths.append(v.strip())

        media_notes = inspect_creative_media(list(set(media_paths)), client)

        prompt = f"""
You are a senior marketing agency budget strategist. Analyze the request and evidence strictly up to cutoff `as_of = {as_of}`.
Rules:
1. Only fund eligible scopes/ads that satisfy the client's primary objective AND stay within secondary metric limits.
2. Leave unsupported or unsafe budget in `unallocated_budget_usd`. Ensure sum(allocations.amount_usd) + unallocated_budget_usd == client budget.
3. Cite exact evidence IDs, timestamps, or creative elements. Propose A/B tests when more evidence is needed.

{few_shot_context}

--- REQUEST ---
{request_text}

--- CAMPAIGN BRIEF ---
{brief_text}

--- DATABASE RECORDS (Filtered <= {as_of}) ---
{json.dumps(db_records, default=str)[:28000]}

--- VISUAL CREATIVE NOTES ---
{json.dumps(media_notes, indent=2)}
"""

        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CampaignPlan,
                temperature=0.1,
            ),
        )

        if resp.usage_metadata:
            total_in_tokens += resp.usage_metadata.prompt_token_count or 0
            total_out_tokens += resp.usage_metadata.candidates_token_count or 0

        plan = CampaignPlan.model_validate_json(resp.text)

        results.append({
            "case_id": case_id,
            "allocations_json": json.dumps([x.model_dump() for x in plan.allocations_json]),
            "unallocated_budget_usd": round(plan.unallocated_budget_usd, 2),
            "decision_metrics_json": json.dumps([x.model_dump() for x in plan.decision_metrics_json]),
            "creative_recommendations_json": json.dumps([x.model_dump() for x in plan.creative_recommendations_json]),
            "comparisons_json": json.dumps([x.model_dump() for x in plan.comparisons_json]),
            "evidence_refs_json": json.dumps([x.model_dump() for x in plan.evidence_refs_json]),
            "rationale": plan.rationale.replace("\n", " ").strip(),
        })
        print(f"[{idx + 1}/{len(df)}] Processed {case_id}")

    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path}")

    # Generate evaluation/usage_report.md
    eval_dir = os.path.join(os.path.dirname(__file__), "evaluation")
    os.makedirs(eval_dir, exist_ok=True)
    n_reqs = max(len(df), 1)
    tot_tokens = total_in_tokens + total_out_tokens
    est_cost = (total_in_tokens / 1e6) * 0.15 + (total_out_tokens / 1e6) * 0.60

    usage_md = f"""# Token Usage and Cost Analysis

- **Model Provider:** Google GenAI
- **Model Name:** `gemini-2.5-flash`
- **Total Model Calls:** {n_reqs}
- **Input Tokens:** {total_in_tokens}
- **Output Tokens:** {total_out_tokens}
- **Total Tokens:** {tot_tokens}
- **Average Tokens per Request:** {tot_tokens / n_reqs:.2f}
- **Estimated Total Cost (USD):** ${est_cost:.4f}
- **Estimated Cost per Request (USD):** ${est_cost / n_reqs:.6f}
"""
    with open(os.path.join(eval_dir, "usage_report.md"), "w", encoding="utf-8") as f:
        f.write(usage_md)


if __name__ == "__main__":
    # Pehle test ke liye limit=5 rakhein; full run ke liye limit=None kar dein
    run_agent(input_csv="marketing_requests.csv", output_csv="output.csv", limit=None)
