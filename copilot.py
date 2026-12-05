import json
import re
import glob
import os
import sqlite3
from typing import Literal

import chromadb
import joblib
import numpy as np
import pandas as pd
from chromadb.utils import embedding_functions
from pydantic import BaseModel, ValidationError

from features import build_features, model_matrix
from llm_client import call_llm

DB = "data/tataplay.db"
AS_OF, WIN_START = "2026-03-31", "2025-09-30"
SEGMENTS = "data/clean/segments.csv"
SYSTEM = ("RETENTION BRIEF. Reply with one JSON object only (keys: subscriber_id, "
          "risk_band, recommended_action, policy_source). Use only the policy context.")


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# ---- retrieval (same logic as task4_rag.py) ----
def chunk_text(text, size=400, overlap=60):
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


try:
    EMBED = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
except Exception:
    EMBED = embedding_functions.ONNXMiniLM_L6_V2()

policies = {}
for path in sorted(glob.glob("data/policies/*.txt")):
    with open(path, encoding="utf-8") as f:
        policies[os.path.basename(path)] = f.read()

col = chromadb.Client().create_collection(
    name="copilot", embedding_function=EMBED, metadata={"hnsw:space": "cosine"})
ids, docs, metas = [], [], []
for src, text in policies.items():
    for i, c in enumerate(chunk_text(text)):
        ids.append(f"{src}-{i}"); docs.append(c); metas.append({"source": src})
col.add(ids=ids, documents=docs, metadatas=metas)


def retrieve(query, k=3):
    res = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "text": t}
            for m, t in zip(res["metadatas"][0], res["documents"][0])]


# ---- data ----
model = joblib.load("outputs/churn_model.joblib")
prio = pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id")
seg = pd.read_csv(SEGMENTS).set_index("subscriber_id")["segment_name"]
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)

SQL = """
SELECT s.tenure_months,
       COALESCE(SUM(CASE WHEN r.status='failed' AND r.recharge_date > ?
                          AND r.recharge_date <= ? THEN 1 ELSE 0 END), 0)
FROM subscribers s LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id
WHERE s.subscriber_id = ? GROUP BY s.subscriber_id
"""


def band_for(p):
    return "High" if p >= 0.40 else "Medium" if p >= 0.20 else "Low"


def parse_brief(text, sid, band):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    b = RetentionBrief(**json.loads(m.group(0)))
    if b.subscriber_id != sid or b.risk_band != band:
        raise ValueError("subscriber_id or risk_band does not match the facts sent")
    if b.policy_source not in policies:
        raise ValueError("policy_source is not a real policy file")
    return b


def build_brief(sid):
    tenure, n_failed = con.execute(SQL, (WIN_START, AS_OF, sid)).fetchone()
    tenure, n_failed = int(tenure), int(n_failed)

    sub = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rec = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(sid,))
    row = build_features(sub, rec).replace({None: np.nan})
    assert int(row["n_failed_6m"].iloc[0]) == n_failed, "SQL and features disagree on failures"

    p_file = float(prio.loc[sid, "churn_probability"])
    p_model = float(model.predict_proba(model_matrix(row))[:, 1][0])
    assert abs(p_file - p_model) < 5e-5, f"{sid}: file {p_file} vs model {p_model}"
    band = band_for(p_file)
    segment = seg.loc[sid]

    query = (f"retention offer for a {band} risk subscriber with {tenure} months "
             f"tenure and {n_failed} failed recharges")
    hits = retrieve(query, 3)
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    user = (f"FACTS:\nsubscriber_id: {sid}\nrisk_band: {band}\ntenure_months: {tenure}\n"
            f"failed_recharges_6m: {n_failed}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{context}")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    facts = {"subscriber_id": sid, "risk_band": band, "tenure_months": tenure,
             "failed_recharges_6m": n_failed, "segment": segment,
             "churn_probability": round(p_file, 4)}
    brief, status, error = None, "valid", None
    for attempt in range(2):
        reply = call_llm(messages)
        text = reply if isinstance(reply, str) else str(reply)
        try:
            brief = parse_brief(text, sid, band).model_dump()
            if attempt == 1:
                status = "valid after one retry"
            break
        except (ValueError, ValidationError, json.JSONDecodeError) as e:
            error = str(e)[:200]
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": f"Invalid reply ({error}). "
                          "Reply with one valid JSON object only."}]
    else:
        status = "manual_review"
    return {"facts": facts, "brief": brief, "status": status, "error": None if brief else error}


def expected_action(f):
    if f["risk_band"] != "High":
        return "no retention"
    if f["failed_recharges_6m"] >= 3:
        return "setup call"
    return "15" if f["tenure_months"] >= 12 else "add-on"


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    out = [build_brief(sid) for sid in prio.index]
    with open("outputs/retention_briefs.jsonl", "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    ok = [o for o in out if o["brief"]]
    print("valid briefs:", len(ok), "of", len(out))
    print(pd.Series([o["facts"]["risk_band"] for o in out]).value_counts().to_dict())
    print(pd.Series([o["brief"]["recommended_action"] for o in ok]).value_counts().to_string())
    for o in ok:
        f, b = o["facts"], o["brief"]
        match = expected_action(f) in b["recommended_action"].lower()
        print(f["subscriber_id"], f["risk_band"], f["tenure_months"], f["failed_recharges_6m"],
              f["churn_probability"], "|", b["recommended_action"][:45], "| rule ok:", match)