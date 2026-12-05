"""demo_task1.py -- the four demonstrations for Task 1."""
import mock_llm
from llm_client import call_llm, call_llm_full

# (a) 401 without Authorization, 404 with a wrong URL
mock_llm.reset()
body = {"model": "x", "messages": [{"role": "user", "content": "hi"}]}
r = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=body)
print("(a) no Authorization header ->", r.status_code)
mock_llm.reset()
good = {"Authorization": "Bearer abc", "Content-Type": "application/json"}
r = mock_llm.post("https://openrouter.ai/api/v1/wrong", headers=good, json=body)
print("(a) wrong URL ->", r.status_code)

# (b) finish_reason "length"
mock_llm.reset()
out = call_llm_full([{"role": "user", "content": "Explain how satellite TV works."}], max_tokens=3)
print("(b) finish_reason ->", out["finish_reason"])

# (c) the model has no memory
mock_llm.reset()
print("(c) alone ->", call_llm([{"role": "user", "content": "What is my name?"}]))
mock_llm.reset()
history = [
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"},
]
print("(c) with history ->", call_llm(history))

# (d) 30 calls: exactly 3 rate-limited responses, 33 posts in total
mock_llm.reset()
orig_post, seen = mock_llm.post, {"429": 0}

def counting_post(*a, **k):
    resp = orig_post(*a, **k)
    if resp.status_code == 429:
        seen["429"] += 1
    return resp

mock_llm.post = counting_post
for _ in range(30):
    call_llm([{"role": "user", "content": "Say hello."}])
mock_llm.post = orig_post
print("(d) rate-limited responses:", seen["429"], "| total posts:", mock_llm._state["calls"])