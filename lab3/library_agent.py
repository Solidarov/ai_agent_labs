"""Library assistant agent with manual Gemini function calling.

The model answers questions about a small in-memory book catalog by calling
local tools (find_book, check_availability, calc_fine) in a bounded loop.
"""

import os
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT_DIR, ".env"))

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_STEPS = 6
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

BOOKS = {
    1: {"title": "Кобзар", "author": "Тарас Шевченко", "copies": 3},
    2: {"title": "Лісова пісня", "author": "Леся Українка", "copies": 0},
    3: {"title": "Intermezzo", "author": "Михайло Коцюбинський", "copies": 2},
    4: {"title": "Тіні забутих предків", "author": "Михайло Коцюбинський", "copies": 0},
    5: {"title": "Захар Беркут", "author": "Іван Франко", "copies": 4},
    6: {"title": "Мина Мазайло", "author": "Микола Куліш", "copies": 0},
}


def find_book(query):
    q = str(query).lower()
    found = [
        {"id": i, "title": b["title"], "author": b["author"]}
        for i, b in BOOKS.items()
        if q in b["title"].lower() or q in b["author"].lower()
    ]
    if found:
        return found
    return {"error": "Книг за запитом не знайдено"}


def check_availability(book_id):
    book_id = int(book_id)
    if book_id not in BOOKS:
        return {"error": "Книги з таким id не існує"}
    return {"book_id": book_id, "copies_available": BOOKS[book_id]["copies"]}


def calc_fine(days_overdue, rate_per_day=2.0):
    days_overdue = int(days_overdue)
    if days_overdue < 0:
        return {"error": "Кількість днів не може бути від'ємною"}
    return {"fine_uah": round(days_overdue * float(rate_per_day), 2)}


TOOLS = {
    "find_book": find_book,
    "check_availability": check_availability,
    "calc_fine": calc_fine,
}


def decl(name, description, props, required):
    return types.FunctionDeclaration(
        name=name,
        description=description,
        parameters={"type": "object", "properties": props, "required": required},
    )


DECLARATIONS = [
    decl(
        "find_book",
        "Шукає книги в каталозі за частиною назви або прізвища автора. "
        "Повертає id, назву й автора; про наявність примірників не повідомляє.",
        {"query": {"type": "string", "description": "Напр.: «Кобзар»"}},
        ["query"],
    ),
    decl(
        "check_availability",
        "Повертає кількість вільних примірників книги за числовим id. "
        "id можна отримати лише з find_book.",
        {"book_id": {"type": "integer", "description": "id книги"}},
        ["book_id"],
    ),
    decl(
        "calc_fine",
        "Обчислює штраф за прострочення повернення книги в гривнях.",
        {
            "days_overdue": {"type": "integer", "description": "Днів прострочення"},
            "rate_per_day": {
                "type": "number",
                "description": "Тариф, грн/день; за замовчуванням 2.0",
            },
        },
        ["days_overdue"],
    ),
]

SYSTEM = (
    "Ти — помічник бібліотекаря. Для відповідей про каталог, наявність книг і штрафи "
    "обов'язково використовуй інструменти, не вигадуй дані. Відповідай українською."
)
CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM,
    tools=[types.Tool(function_declarations=DECLARATIONS)],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


def generate_with_retry(contents, retries=3):
    for attempt in range(retries):
        try:
            return client.models.generate_content(
                model=MODEL, contents=contents, config=CONFIG
            )
        except errors.ClientError as e:
            if e.code != 429:
                raise
            text = str(e)
            if "PerDay" in text:
                raise SystemExit(
                    f"Вичерпано добовий ліміт моделі {MODEL}. Спробуйте пізніше "
                    "або задайте іншу модель у GEMINI_MODEL."
                ) from None
            m = re.search(r"'retryDelay': '(\d+)s'", text)
            delay = int(m.group(1)) + 1 if m else 60
            if delay > 90 or attempt == retries - 1:
                raise
            print(f"[ліміт API] чекаю {delay} с…")
            time.sleep(delay)


def run_agent(question):
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
    for step in range(1, MAX_STEPS + 1):
        resp = generate_with_retry(contents)
        calls = resp.function_calls
        if not calls:
            return resp.text
        contents.append(resp.candidates[0].content)
        parts = []
        for c in calls:
            args = dict(c.args or {})
            result = TOOLS[c.name](**args)
            print(f"[крок {step}] {c.name}({args}) -> {result}")
            parts.append(
                types.Part.from_function_response(name=c.name, response={"result": result})
            )
        contents.append(types.Content(role="user", parts=parts))
    return "Перевищено ліміт кроків."


if __name__ == "__main__":
    for q in [
        "Які книги є в Коцюбинського?",
        "Скільки штрафу за 12 днів прострочення при тарифі 3 грн на день?",
        "Чи можна зараз взяти «Захар Беркут»?",
        "Чи є в наявності «Мина Мазайло»?",
        "Що таке бібліотечний формуляр?",
    ]:
        print(f"\nЗапит: {q}")
        print(f"Відповідь: {run_agent(q)}")
