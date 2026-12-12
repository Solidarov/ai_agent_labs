"""Library assistant agent that follows the text-based ReAct pattern.

Usage:
    python lab4/library_agent.py                 # chat with short-term memory
    python lab4/library_agent.py "запитання"     # a single task
    python lab4/library_agent.py --tasks         # test tasks and a sample dialogue,
                                                 # saved to results/library_chains.md
"""

import os
import sys

from react import build_system, chat, history_context, run_react
from transcript import RESULTS_DIR, capture_output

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

TOOL_DOC = """\
find_book(query: str) — пошук книг за частиною назви або прізвища автора;
  повертає id, title, author. Наявність не показує.
check_availability(book_id: int) — кількість вільних примірників за id
  (id дає find_book).
calc_fine(days_overdue: int, rate_per_day: float = 2.0) — штраф за
  прострочення в гривнях."""

SYSTEM = build_system(
    "Ти — помічник бібліотекаря.",
    TOOL_DOC,
    "Не вигадуй даних: факти про книги бери лише з інструментів.",
)

TASKS = [
    "Чи можна зараз взяти «Лісову пісню»? Якщо ні, скільки є вільних "
    "примірників «Захара Беркута»?",
    "Хто автор книги «Intermezzo» і скільки її примірників вільно?",
    "Яких книг вільно більше: «Кобзар» чи «Захар Беркут», і на скільки?",
    "Я прострочив «Кобзар» на 9 днів, тариф 3.5 грн на день. Який штраф і чи є "
    "ще вільні примірники цієї книги?",
    "Чи вільна книга «Мина Мазайло»? Якщо ні, чи є вільні книги Шевченка?",
]
DIALOGUE = ["Які книги Коцюбинського є в каталозі?", "А скільки їх вільних?"]


def ask(question, context=""):
    return run_react(question, TOOLS, SYSTEM, context)


def run_tasks():
    lines = ["# Ланцюжки Thought – Action – Observation агента «Бібліотека»"]

    def solve(title, question, context=""):
        print(f"\n=== {question}")
        with capture_output() as log:
            answer, steps = ask(question, context)
        lines.append(
            f"\n## {title}\n\n**Запит:** {question}\n\n```text\n"
            f"{log.getvalue().strip()}\n```\n\nКроків: {steps}"
        )
        return answer

    for i, task in enumerate(TASKS, 1):
        solve(f"Завдання {i}", task)
    history = []
    for i, question in enumerate(DIALOGUE, 1):
        answer = solve(f"Діалог, репліка {i}", question, history_context(history))
        history.append((question, answer))
    with open(os.path.join(RESULTS_DIR, "library_chains.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if "--tasks" in sys.argv:
        run_tasks()
    elif len(sys.argv) > 1:
        print(ask(" ".join(sys.argv[1:]))[0])
    else:
        chat(ask)
