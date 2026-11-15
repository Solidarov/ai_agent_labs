"""Index the corpus (600/100 chunks, collection "docs") and answer a fixed
set of questions with RAG (calls the Gemini LLM once per question).

Run from the repo root or from lab2/:
    .venv/bin/python lab2/demo_qa.py
Results are saved to lab2/results/qa_demo.md.
"""

import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rag  # noqa: E402

CHUNK_SIZE = 600
OVERLAP = 100
K = 3
COLLECTION = "docs"
RESULTS_PATH = os.path.join(rag.LAB_DIR, "results", "qa_demo.md")

# (question, file where the answer is expected)
QUESTIONS = [
    ("Скільки кілокалорій містить грам білка порівняно з жирами?", "01_proteins.txt"),
    ("Хто і в якому році запропонував назву «глікоген»?", "03_carbohydrates.txt"),
    ("Скільки вітамінів відомо науці та хто першим виділив тіамін?", "04_vitamins.txt"),
    ("Яку кількість харчових волокон рекомендують споживати щодня?", "05_fiber.txt"),
    (
        "Скільки питної води потрібно людині на добу згідно з принципами здорового харчування?",
        "06_balanced_diet.txt",
    ),
    (
        "Хто ввів у вжиток термін «середземноморська дієта» і коли?",
        "07_mediterranean_diet.txt",
    ),
]


def excerpt(text, n=150):
    """One-line excerpt of a chunk, safe for a markdown table cell."""
    short = " ".join(text.split())[:n]
    return short.replace("|", "\\|") + ("…" if len(text) > n else "")


def main():
    # split_text self-check
    n_test = len(rag.split_text("a" * 10000, 500, 100))
    assert n_test == 25, n_test
    print(f"Самоперевірка split_text: {n_test} чанків (очікується 25)")

    # indexing (upsert, so re-running does not duplicate)
    total = rag.build_index(
        chunk_size=CHUNK_SIZE, overlap=OVERLAP, collection_name=COLLECTION
    )
    count = rag.get_collection(COLLECTION).count()
    assert count == total, (count, total)
    print(f"Чанків у колекції '{COLLECTION}': {count}")

    # questions
    results = []
    for question, expected in QUESTIONS:
        text, hits = rag.answer(question, k=K, collection_name=COLLECTION)
        print("\n" + "=" * 70)
        print(f"Запитання: {question}")
        print(f"Відповідь: {text}")
        print("Джерела:")
        for i, h in enumerate(hits, 1):
            print(
                f"[{i}] {h['source']} (чанк {h['chunk']}), подібність {h['score']:.3f}"
            )
        results.append((question, expected, text, hits))

    # save markdown report
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    lines = [
        "# Базова RAG-система: відповіді на запитання",
        "",
        f"- Дата: {datetime.now():%Y-%m-%d %H:%M}",
        f"- LLM: `{rag.MODEL}`",
        f"- Модель ембедингів: `{rag.EMBED_MODEL_NAME}`",
        f"- chunk_size / overlap: {CHUNK_SIZE} / {OVERLAP}",
        f"- k: {K}",
        f"- Колекція: `{COLLECTION}`, усього чанків: {count}",
        "",
    ]
    for n, (question, expected, text, hits) in enumerate(results, 1):
        lines += [
            f"## Запитання {n}",
            "",
            f"**Запитання:** {question}",
            "",
            f"**Очікуване джерело:** `{expected}`",
            "",
            "**Відповідь:**",
            "",
            text.strip(),
            "",
            "| # | Файл | Чанк | Подібність | Фрагмент |",
            "|---|------|------|------------|----------|",
        ]
        for i, h in enumerate(hits, 1):
            lines.append(
                f"| {i} | {h['source']} | {h['chunk']} | {h['score']:.3f} | {excerpt(h['text'])} |"
            )
        lines.append("")
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nРезультати збережено: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
