"""task2_classifier.py -- weak, zero-shot and few-shot ticket classifiers."""
import os

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import call_llm

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}

WEAK = "TICKET CLASSIFIER. Classify the ticket."

STRONG = (
    "TICKET CLASSIFIER. You are a support-desk assistant for a DTH TV provider. "
    "Classify the customer's ticket into exactly one of these four labels: "
    "billing, signal, plan_change, cancellation. "
    "Respond with only the label, in lower case, and nothing else. "
    "Do not create new labels."
)

FEW_SHOT = STRONG + "\n\nExamples:\n{examples}"


def llm_step(prompt_value):
    """Plain function in the chain: prompt value -> call_llm -> reply text."""
    messages = [
        {"role": ROLE_MAP[m.type], "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return call_llm(messages)


def build_chain(system_text):
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_text), ("human", "{ticket}")]
    )
    return prompt | llm_step | StrOutputParser()


def run(chain, tickets, examples_text):
    mock_llm.reset()
    outputs = []
    for text in tickets["text"]:
        outputs.append(chain.invoke({"ticket": text, "examples": examples_text}))
    return outputs


def report(name, outputs, truth):
    valid = sum(o.strip() in LABELS for o in outputs)
    correct = sum(o.strip() == t for o, t in zip(outputs, truth))
    print(f"{name}: valid {valid}/{len(outputs)}, correct {correct} "
          f"({correct / len(outputs):.2%})")


tickets = pd.read_csv("data/raw/tickets.csv", dtype=str)
tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
print("usable tickets:", len(tickets))

shots = pd.read_csv("data/raw/few_shot_examples.csv", dtype=str)
examples_text = "\n\n".join(
    f"Ticket: {t}\nLabel: {l}" for t, l in zip(shots["text"], shots["label"])
)

truth = tickets["true_category"].tolist()
weak_out = run(build_chain(WEAK), tickets, examples_text)
zero_out = run(build_chain(STRONG), tickets, examples_text)
few_out = run(build_chain(FEW_SHOT), tickets, examples_text)

report("weak", weak_out, truth)
report("zero-shot", zero_out, truth)
report("few-shot", few_out, truth)

os.makedirs("outputs", exist_ok=True)
pd.DataFrame({
    "ticket_id": tickets["ticket_id"],
    "true_category": truth,
    "zero_shot": [o.strip() for o in zero_out],
    "few_shot": [o.strip() for o in few_out],
}).to_csv("outputs/ticket_classification.csv", index=False)

print("\nTickets few-shot still gets wrong:")
for i, (o, t) in enumerate(zip(few_out, truth)):
    if o.strip() != t:
        print(tickets["ticket_id"][i], "| true:", t, "| got:", o.strip())
        print("   ", tickets["text"][i])