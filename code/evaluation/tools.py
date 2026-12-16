import os
import glob
import json
import sqlite3
import pandas as pd
from google import genai
from google.genai import types

DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))


def read_campaign_brief(campaign_id: str) -> str:
    """campaign_briefs/ folder se matching brief file read karta hai."""
    brief_dir = os.path.join(DATASET_DIR, "campaign_briefs")
    if not os.path.exists(brief_dir):
        return f"No brief directory found at {brief_dir}"

    for fname in os.listdir(brief_dir):
        if campaign_id in fname:
            with open(os.path.join(brief_dir, fname), "r", encoding="utf-8", errors="ignore") as f:
                return f.read()

    # Fallback: search content if filename doesn't contain campaign_id
    for fname in os.listdir(brief_dir):
        fpath = os.path.join(brief_dir, fname)
        if os.path.isfile(fpath):
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
                if campaign_id in text:
                    return text
    return f"Brief not found for {campaign_id}"


def query_all_sqlite_records(case_id: str, campaign_id: str, as_of: str) -> dict:
    """Sabhi 8 SQLite databases se relevant rows nikalta hai aur as_of cutoff lagata hai."""
    context = {}
    sqlite_files = sorted(glob.glob(os.path.join(DATASET_DIR, "*.sqlite")))

    for db_path in sqlite_files:
        db_name = os.path.basename(db_path).replace(".sqlite", "")
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        context[db_name] = {}

        for table in tables:
            cols = [c[1] for c in conn.execute(f"PRAGMA table_info({table})").fetchall()]
            where_clauses = []
            params = []

            if "case_id" in cols and case_id:
                where_clauses.append("case_id = ?")
                params.append(case_id)
            elif "campaign_id" in cols and campaign_id:
                where_clauses.append("campaign_id = ?")
                params.append(campaign_id)

            # Enforce as_of cutoff on any date/timestamp column
            for date_col in ["date", "publication_date", "report_date", "created_at", "as_of", "end_date"]:
                if date_col in cols and as_of:
                    where_clauses.append(f"({date_col} IS NULL OR {date_col} <= ?)")
                    params.append(as_of)

            query = f"SELECT * FROM {table}"
            if where_clauses:
                query += " WHERE " + " AND ".join(where_clauses)
            query += " LIMIT 150"

            rows = [dict(r) for r in conn.execute(query, params).fetchall()]
            context[db_name][table] = rows

        conn.close()
    return context


def inspect_creative_media(media_rel_paths: list[str], client: genai.Client) -> dict:
    """Local images/videos ko Gemini VLM se inspect karke visual summary nikalta hai."""
    insights = {}
    for rel_path in media_rel_paths[:4]:  # Token limit bachane ke liye max 4 creatives per case
        full_path = os.path.join(DATASET_DIR, rel_path) if not os.path.isabs(rel_path) else rel_path
        if not os.path.exists(full_path):
            full_path = os.path.join(DATASET_DIR, "media", os.path.basename(rel_path))
        if not os.path.exists(full_path):
            continue

        ext = os.path.splitext(full_path)[1].lower()
        if ext in [".jpg", ".jpeg", ".png", ".webp"]:
            with open(full_path, "rb") as f:
                img_bytes = f.read()
            mime = "image/png" if ext == ".png" else "image/jpeg"
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type=mime),
                    "Briefly list key visual objects, text/headline, call-to-action, and any quality/mismatch issues in 2 sentences."
                ]
            )
            insights[rel_path] = resp.text.strip()
    return insights
