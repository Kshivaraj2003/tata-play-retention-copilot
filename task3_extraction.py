"""task3_extraction.py -- validated structured extraction with retry."""
import json
import os
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm

ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}
MAX_RETRIES = 2


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# ---- three hand-made inputs: what Pydantic does ----
ok = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
print('urgency "3" ->', repr(ok.urgency), type(ok.urgency).__name__)
for label, bad in [("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                   ('category="refund"', dict(category="refund", urgency=3, wants_refund=False))]:
    try:
        TicketRecord(**bad)
    except ValidationError as e:
        err = e.errors()[0]
        print(f"{label} -> field: {err['loc'][0]}, error type: {err['type']}")

# ---- the chain ----
parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Extract the fields from the support ticket. "
               "Reply with one JSON object only.\n{format_instructions}"),
    ("human", "{ticket}"),
]).partial(format_instructions=parser.get_format_instructions())


def to_dicts(prompt_value):
    return [{"role": ROLE_MAP[m.type], "content": m.content} for m in prompt_value.to_messages()]


def first_failure_kind(reply, ticket_text):
    try:
        d = json.loads(reply)
    except json.JSONDecodeError:
        return ("unreadable ticket, no JSON" if ticket_text.strip() in ("", "...")
                else "JSON wrapped in chatty prose")
    if d.get("urgency") not in range(1, 6):
        return "valid JSON, urgency out of range"
    return "valid JSON, category outside list"


def extract(ticket_text):
    msgs = to_dicts(prompt.invoke({"ticket": ticket_text}))
    first_kind = None
    for attempt in range(1, MAX_RETRIES + 2):
        reply = call_llm(msgs)
        try:
            return parser.parse(reply), attempt, first_kind
        except OutputParserException as e:
            if first_kind is None:
                first_kind = first_failure_kind(reply, ticket_text)
            if attempt == MAX_RETRIES + 1:
                break
            msgs += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    return None, attempt, first_kind


# ---- count rate-limited responses ----
orig_post, seen = mock_llm.post, {"429": 0}


def counting_post(*a, **k):
    r = orig_post(*a, **k)
    if r.status_code == 429:
        seen["429"] += 1
    return r


mock_llm.post = counting_post

tickets = pd.read_csv("data/raw/tickets.csv", dtype=str)
mock_llm.reset()
rows, outcome, kinds, valid_records = [], Counter(), Counter(), []
for tid, text in zip(tickets["ticket_id"], tickets["text"]):
    rec, attempts, first_kind = extract(text)
    if first_kind:
        kinds[first_kind] += 1
    if rec is None:
        status = "manual_review"
        outcome["manual_review"] += 1
    else:
        status = "valid"
        outcome["valid on first attempt" if attempts == 1 else "valid after one retry"] += 1
        valid_records.append(rec)
    rows.append({"ticket_id": tid, "status": status, "attempts": attempts,
                 "record": json.loads(rec.model_dump_json()) if rec else None})
mock_llm.post = orig_post

os.makedirs("outputs", exist_ok=True)
with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

print("\nOutcomes:", dict(outcome))
print("First-attempt failures:", sum(kinds.values()), dict(kinds))
print("Rate-limited responses recovered:", seen["429"])
print("Valid records:", len(valid_records),
      "| wants_refund true:", sum(r.wants_refund for r in valid_records),
      "| null subscriber_id:", sum(r.subscriber_id is None for r in valid_records))