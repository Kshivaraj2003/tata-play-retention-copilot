"""llm_client.py -- a reliable client for the chat-completion API.

By default every request goes to the offline mock (mock_llm.py).
Setting the environment variable LLM_MODE=live sends the same request to a
real endpoint instead, using LLM_API_URL and LLM_API_KEY from the environment.
No key is ever written in the code.
"""
import logging
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3

log = logging.getLogger(__name__)


class LLMError(Exception):
    """Base class for all errors raised by this client."""


class LLMBadRequestError(LLMError):
    """HTTP 400: the request payload was invalid."""


class LLMAuthError(LLMError):
    """HTTP 401: the Authorization header is missing or invalid."""


class LLMNotFoundError(LLMError):
    """HTTP 404: the URL is wrong."""


class LLMRateLimitError(LLMError):
    """HTTP 429 that kept happening after all retries."""


def _live_mode():
    """Return True when LLM_MODE=live is set in the environment."""
    return os.environ.get("LLM_MODE", "").lower() == "live"


def _api_key():
    """Read the API key from the environment (a placeholder is used for the mock)."""
    key = os.environ.get("LLM_API_KEY")
    if _live_mode() and not key:
        raise LLMAuthError("LLM_MODE=live needs the LLM_API_KEY environment variable.")
    return key or "mock-key"


def _post(headers, payload):
    """Send one request: to the real endpoint in live mode, otherwise to the mock."""
    if _live_mode():
        import requests  # imported only when a real call is wanted

        url = os.environ.get("LLM_API_URL", mock_llm.URL)
        return requests.post(url, headers=headers, json=payload, timeout=60)
    return mock_llm.post(mock_llm.URL, headers=headers, json=payload)


def _error_for(status):
    """Turn a non-200 status code into a clear exception."""
    if status == 400:
        return LLMBadRequestError("400 Bad Request: check the model and messages in the payload.")
    if status == 401:
        return LLMAuthError("401 Unauthorized: the Authorization: Bearer header is missing or invalid.")
    if status == 404:
        return LLMNotFoundError("404 Not Found: the endpoint URL is wrong.")
    if status == 429:
        return LLMRateLimitError(f"429 Rate limited: still failing after {MAX_RETRIES} retries.")
    return LLMError(f"Unexpected HTTP status {status}.")


def call_llm_full(messages, temperature=0.0, max_tokens=300):
    """Call the chat API and return {"text": ..., "finish_reason": ...}.

    Retries only on 429, at most MAX_RETRIES times, waiting BASE_DELAY * 2**n
    seconds before retry number n (n = 0, 1, 2). Raises a clear error without
    retrying for 400, 401 and 404. Logs a warning when finish_reason is "length".
    """
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {_api_key()}",
        "Content-Type": "application/json",
    }
    for attempt in range(MAX_RETRIES + 1):
        resp = _post(headers, payload)
        if resp.status_code == 200:
            break
        if resp.status_code == 429 and attempt < MAX_RETRIES:
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        raise _error_for(resp.status_code)

    choice = resp.json()["choices"][0]
    finish = choice["finish_reason"]
    if finish == "length":
        log.warning("Reply was cut off: finish_reason is 'length' (max_tokens=%s).", max_tokens)
    return {"text": choice["message"]["content"], "finish_reason": finish}


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the chat API and return only the reply text (see call_llm_full)."""
    return call_llm_full(messages, temperature, max_tokens)["text"]