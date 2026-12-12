"""Long-term memory: facts about the user stored in a JSON file.

recall() ranks records by recency + importance + relevance (each in 0..1) and
ignores records that share no words with the query.
"""

import json
import os
import re
import time

MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.json")
HOURLY_DECAY = 0.995
# Stem of "користувач": present in almost every fact, so it is ignored when the
# query has more specific words.
STOP_STEMS = {"корис"}


def _load():
    if not os.path.exists(MEMORY_FILE):
        return []
    with open(MEMORY_FILE, encoding="utf-8") as f:
        return json.load(f)


def _save(items):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def _words(text):
    """Set of word stems (first five letters) as a rough lemmatization."""
    # The apostrophe is dropped, otherwise "ім'я" splits into "ім" and "я".
    text = re.sub(r"(?<=\w)['’ʼ`](?=\w)", "", str(text).lower())
    return {w[:5] for w in re.findall(r"\w+", text) if len(w) > 2}


def remember(fact, importance=5):
    fact = str(fact).strip()
    if not fact:
        return {"error": "Факт не може бути порожнім"}
    importance = min(10, max(1, int(importance)))
    # The same fact saved again only refreshes its time and importance.
    items = [i for i in _load() if i["fact"].lower() != fact.lower()]
    items.append({"fact": fact, "importance": importance, "ts": time.time()})
    _save(items)
    return {"status": "saved", "fact": fact, "importance": importance}


def score(item, query_words):
    hours = (time.time() - item["ts"]) / 3600
    recency = HOURLY_DECAY**hours
    importance = item["importance"] / 10
    relevance = len(query_words & _words(item["fact"])) / len(query_words)
    return recency + importance + relevance


def recall(query, k=3):
    words = _words(query)
    # A query like "користувач" has no specific words: it asks for all facts.
    query_words = words - STOP_STEMS or words
    matched = [i for i in _load() if query_words & _words(i["fact"])]
    if not matched:
        return {
            "error": "Фактів за запитом не знайдено. Спробуй інші слова або "
            "запит «користувач», щоб отримати всі факти."
        }
    matched.sort(key=lambda i: score(i, query_words), reverse=True)
    return [
        {
            "fact": i["fact"],
            "saved_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(i["ts"])),
            "score": round(score(i, query_words), 2),
        }
        for i in matched[: max(1, int(k))]
    ]
