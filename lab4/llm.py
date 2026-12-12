"""The only place where the lab talks to an LLM provider (Gemini or Groq).

llm() takes the history as (role, text) pairs, so the agents do not depend on
the provider, which is chosen by LLM_PROVIDER ("gemini" by default or "groq").
STATS accumulates the number of model calls and tokens.
"""

import os
import re
import time

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT_DIR, ".env"))

PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
if PROVIDER == "gemini":
    MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
elif PROVIDER == "groq":
    MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
    GROQ_API_KEY = os.environ["GROQ_API_KEY"]
else:
    raise SystemExit(f"Невідомий LLM_PROVIDER: {PROVIDER}. Доступні: gemini, groq")

REQUEST_DELAY = float(os.environ.get("REQUEST_DELAY", "4"))
RETRIES = 5
MAX_WAIT = 90

STATS = {"calls": 0, "tokens": 0}


def stop_on_daily_limit():
    raise SystemExit(
        f"Вичерпано добовий ліміт моделі {MODEL}. Спробуйте пізніше або задайте "
        f"іншу модель у {PROVIDER.upper()}_MODEL."
    ) from None


def call_gemini(messages, system, stop):
    """Return (text, total tokens)."""
    contents = [
        types.Content(role=role, parts=[types.Part.from_text(text=text)])
        for role, text in messages
    ]
    config = types.GenerateContentConfig(
        system_instruction=system, stop_sequences=stop or []
    )
    for attempt in range(RETRIES):
        try:
            time.sleep(REQUEST_DELAY)
            resp = client.models.generate_content(
                model=MODEL, contents=contents, config=config
            )
            usage = resp.usage_metadata
            return resp.text or "", (usage.total_token_count or 0) if usage else 0
        except errors.APIError as e:
            if e.code == 503 and attempt < RETRIES - 1:
                print("[модель перевантажена] чекаю 30 с…")
                time.sleep(30)
                continue
            if e.code != 429:
                raise
            text = str(e)
            if "PerDay" in text:
                stop_on_daily_limit()
            m = re.search(r"'retryDelay': '(\d+)s'", text)
            delay = int(m.group(1)) + 1 if m else 60
            if delay > MAX_WAIT or attempt == RETRIES - 1:
                raise
            print(f"[ліміт API] чекаю {delay} с…")
            time.sleep(delay)


def call_groq(messages, system, stop):
    """Return (text, total tokens). The API is OpenAI-compatible."""
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}]
        + [
            {"role": "assistant" if role == "model" else "user", "content": text}
            for role, text in messages
        ],
    }
    if stop:
        body["stop"] = stop
    for attempt in range(RETRIES):
        time.sleep(REQUEST_DELAY)
        resp = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json=body,
            timeout=120,
        )
        if resp.ok:
            data = resp.json()
            text = data["choices"][0]["message"].get("content") or ""
            return text, data["usage"]["total_tokens"]
        if resp.status_code == 429 and "per day" in resp.text:
            stop_on_daily_limit()
        delay = int(float(resp.headers.get("retry-after", 30))) + 1
        retriable = resp.status_code == 429 or resp.status_code >= 500
        if not retriable or delay > MAX_WAIT or attempt == RETRIES - 1:
            raise RuntimeError(f"Groq API {resp.status_code}: {resp.text}")
        print(f"[ліміт API або збій сервера] чекаю {delay} с…")
        time.sleep(delay)


def llm(messages, system, stop=None):
    call = call_gemini if PROVIDER == "gemini" else call_groq
    text, tokens = call(messages, system, stop)
    STATS["calls"] += 1
    STATS["tokens"] += tokens
    return text
