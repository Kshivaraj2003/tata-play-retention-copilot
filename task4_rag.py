"""task4_rag.py -- chunk, embed, retrieve, calibrate and ground the policy assistant."""
import glob
import os
import re

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

import mock_llm
from llm_client import call_llm

FALLBACK = "I don't have enough information to answer that."

# ---- embedding function (SentenceTransformer, else Chroma's ONNX build) ----
try:
    EMBED = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    EMBED_NAME = "SentenceTransformer all-MiniLM-L6-v2"
except Exception as e:
    EMBED = embedding_functions.ONNXMiniLM_L6_V2()
    EMBED_NAME = "Chroma ONNXMiniLM_L6_V2 (PyTorch not available)"
print("Embedding function:", EMBED_NAME)

# ---- (a) chunking ----
def chunk_text(text, size=400, overlap=60):
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


policies = {}
for path in sorted(glob.glob("data/policies/*.txt")):
    with open(path, encoding="utf-8") as f:
        policies[os.path.basename(path)] = f.read()
print("policy files:", list(policies))

client = chromadb.Client()


def build_collection(name, size, overlap):
    col = client.create_collection(name=name, embedding_function=EMBED,
                                   metadata={"hnsw:space": "cosine"})
    ids, docs, metas, per_file = [], [], [], {}
    for src, text in policies.items():
        chunks = chunk_text(text, size, overlap)
        per_file[src] = len(chunks)
        for i, c in enumerate(chunks):
            ids.append(f"{src}-{i}")
            docs.append(c)
            metas.append({"source": src, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, per_file


def retrieve(col, query, k=3):
    res = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


# ---- the evaluation questions ----
ev = pd.read_csv("data/raw/policy_eval.csv", dtype=str)
NONE_VALUES = {"", "none", "n/a", "nan", "null", "unanswerable"}
ev["answerable"] = ~ev["expected_file"].fillna("").str.strip().str.lower().isin(NONE_VALUES)
print("answerable:", int(ev["answerable"].sum()), "| unanswerable:", int((~ev["answerable"]).sum()))
print("distinct expected_file values:", ev["expected_file"].unique().tolist())

col, per_file = build_collection("policies_400", 400, 60)
print("\n(a) chunks per file:", per_file, "| total:", sum(per_file.values()))

# ---- (b)/(c) retrieval evaluation ----
rows = []
for _, r in ev.iterrows():
    hits = retrieve(col, r["question"])
    rows.append({"hits": hits, "top1": hits[0]})
ev["top1_source"] = [x["top1"]["source"] for x in rows]
ev["top1_similarity"] = [x["top1"]["similarity"] for x in rows]
ev["hit_at_3"] = [r["expected_file"] in [h["source"] for h in x["hits"]]
                  if r["answerable"] else None for (_, r), x in zip(ev.iterrows(), rows)]

ans, una = ev[ev["answerable"]], ev[~ev["answerable"]]
print("\n(b) top-3 file hits:", int(ans["hit_at_3"].sum()), "of", len(ans))
print("    top-1 file correct:", int((ans["top1_source"] == ans["expected_file"]).sum()), "of", len(ans))
print(f"(c) answerable top-1 similarity: {ans['top1_similarity'].min():.3f} to "
      f"{ans['top1_similarity'].max():.3f} (mean {ans['top1_similarity'].mean():.2f})")
print("    unanswerable top-1 similarities:", [round(s, 3) for s in una["top1_similarity"]])
closest = una.sort_values("top1_similarity").iloc[-1]
print("    closest unanswerable:", round(closest["top1_similarity"], 3), "|", closest["question"],
      "| matched", closest["top1_source"])

# keyword baseline
def words(t):
    return set(re.findall(r"[a-z]+", t.lower())) - mock_llm.STOP


policy_words = {s: words(t) for s, t in policies.items()}


def keyword_pick(q):
    best, best_n = None, -1
    for s in sorted(policy_words):
        n = len(words(q) & policy_words[s])
        if n > best_n:
            best, best_n = s, n
    return best


kw_correct = sum(keyword_pick(r["question"]) == r["expected_file"] for _, r in ans.iterrows())
print("    keyword baseline top-1 correct:", kw_correct, "of", len(ans))

# ---- (d) calibrate and ground ----
threshold = (una["top1_similarity"].max() + ans["top1_similarity"].min()) / 2
margin = ans["top1_similarity"].min() - una["top1_similarity"].max()
print(f"\n(d) threshold = {threshold:.3f} | window between ranges = {margin:.3f}")

GROUNDED_SYS = ("POLICY ASSISTANT. Answer the question using only the context below. "
                "If the context does not contain the answer, say you do not have enough "
                "information to answer that.")
UNGROUNDED_SYS = "POLICY ASSISTANT. Answer the question."


def user_message(hits, question):
    ctx = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    return f"CONTEXT:\n{ctx}\nQUESTION:\n{question}"


def answer(c, question, k=3):
    hits = retrieve(c, question, k)
    sources = [h["source"] for h in hits]
    if hits[0]["similarity"] < threshold:
        return FALLBACK, sources
    msgs = [{"role": "system", "content": GROUNDED_SYS},
            {"role": "user", "content": user_message(hits, question)}]
    return call_llm(msgs), sources


def ungrounded(question):
    return call_llm([{"role": "system", "content": UNGROUNDED_SYS},
                     {"role": "user", "content": question}])


def contains(ans_text, fact):
    return str(fact).lower() in ans_text.lower()


mock_llm.reset()
g = [answer(col, q)[0] for q in ev["question"]]
mock_llm.reset()
u = [ungrounded(q) for q in ev["question"]]
ev["grounded_answer"], ev["ungrounded_answer"] = g, u

g_ok = sum(contains(a, f) for a, f, ok in zip(g, ev["expected_fact"], ev["answerable"]) if ok)
fb = sum(a == FALLBACK for a, ok in zip(g, ev["answerable"]) if not ok)
print("    grounded answers containing the expected fact:", g_ok, "of", len(ans))
print("    unanswerable questions getting the fallback:", fb, "of", len(una))
print("    distinct ungrounded answers:", len(set(u)))

os.makedirs("outputs", exist_ok=True)
ev[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3",
    "grounded_answer", "ungrounded_answer"]].to_csv("outputs/rag_eval.csv", index=False)

# ---- (e) chunk size matters ----
col2, per_file2 = build_collection("policies_200", 200, 30)
print("\n(e) size=200, overlap=30 -> chunks:", sum(per_file2.values()), per_file2)
in_top3 = 0
for _, r in ans.iterrows():
    hits = retrieve(col2, r["question"])
    if any(contains(h["text"], r["expected_fact"]) for h in hits):
        in_top3 += 1
mock_llm.reset()
g2 = [answer(col2, q)[0] for q in ans["question"]]
g2_ok = sum(contains(a, f) for a, f in zip(g2, ans["expected_fact"]))
print("    expected fact in top-3 chunks:", in_top3, "of", len(ans))
print("    grounded answers containing it:", g2_ok, "of", len(ans))