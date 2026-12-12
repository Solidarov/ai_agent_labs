"""Compare ReAct and Plan-and-Execute on one test set.

Every result is written to results/evaluation_runs.json at once, so an
interrupted run (e.g. by the daily API limit) continues from the same place.
The report for the current model is built from that file:
results/evaluation_<model>.md (tables) and results/delivery_chains_<model>.md
(logs of the first run).

Usage:
    python lab4/evaluation.py [--runs N]   # run missing measurements and report
    python lab4/evaluation.py --runs 1 --tasks 3 7   # only the listed tasks
    python lab4/evaluation.py --report     # rebuild the report, no model calls
"""

import argparse
import json
import os
import re
import tempfile

import memory
from delivery_agent import TOOLS, react, run_plan
from llm import MODEL, STATS
from transcript import RESULTS_DIR, capture_output

RUNS_FILE = os.path.join(RESULTS_DIR, "evaluation_runs.json")
MODES = {"ReAct": react, "Plan-and-Execute": run_plan}
# place_order waits for the user's confirmation and changes the stock.
EVAL_TOOLS = {name: fn for name, fn in TOOLS.items() if name != "place_order"}

# (group, task, keywords that must all be present in the answer)
TASKS = [
    ("коротке", "Знайди ресторан грузинської кухні, скажи ціну хінкалі в ньому та "
     "час доставки.", ["160", "28"]),
    ("коротке", "Скільки коштує «Борщ з пампушками» в ресторані української кухні "
     "і за скільки хвилин його привезуть?", ["135", "21"]),
    ("коротке", "Хочу піцу Діабола. Скільки вона коштує і за скільки хвилин її "
     "привезуть?", ["229", "26"]),
    ("коротке", "Скільки коштують три чізбургери в «Гриль Хаус» і за скільки хвилин "
     "їх привезуть, якщо готують 25 хвилин?", ["597", "40"]),
    ("довге", "Звідки доставка швидша: з «Тбілісо» чи із «Сакури», і на скільки "
     "хвилин?", ["тбілісо", "8"]),
    ("довге", "Скільки разом коштують «Борщ з пампушками» і «Вареники з картоплею» "
     "у «Смачній хаті» та за скільки хвилин їх привезуть?", ["245", "21"]),
    ("довге", "Порівняй час доставки з «Везувія», «Гриль Хаус» і «Смачної хати»: "
     "назви хвилини для кожного з трьох закладів і скажи, хто найшвидший.",
     ["смачн", "21", "26", "гриль", "30"]),
    ("довге", "Маю 500 грн. Хочу «Філадельфія рол» із «Сакури» та «Боул з кіноа» із "
     "«Зеленого листа». Яка загальна сума, чи вистачить грошей і скільки хвилин "
     "триватиме доставка з кожного закладу?", ["495", "36", "34"]),
]


def contains(answer, keyword):
    """Case-insensitive search; a number must not be part of a longer number."""
    if keyword.isdigit():
        return re.search(rf"(?<!\d){keyword}(?!\d)", answer) is not None
    return keyword in answer.lower()


def is_success(question, answer):
    keywords = next(k for _, q, k in TASKS if q == question)
    return all(contains(answer, k) for k in keywords)


def load_runs():
    if not os.path.exists(RUNS_FILE):
        return []
    with open(RUNS_FILE, encoding="utf-8") as f:
        return json.load(f)


def measure(mode, task):
    """Run one task with an empty memory and return the measurements."""
    question = task[1]
    with tempfile.TemporaryDirectory() as tmp:
        memory.MEMORY_FILE = os.path.join(tmp, "memory.json")
        STATS.update(calls=0, tokens=0)
        with capture_output() as log:
            answer, steps = MODES[mode](question, tools=EVAL_TOOLS)
    return {
        "answer": answer,
        "success": is_success(question, answer),
        "steps": steps,
        "calls": STATS["calls"],
        "tokens": STATS["tokens"],
        "log": log.getvalue().strip(),
    }


def evaluate(runs, numbers, modes):
    results = load_runs()
    done = {(r["model"], r["mode"], r["run"], r["question"]) for r in results}
    for run in range(1, runs + 1):
        for task in (TASKS[n - 1] for n in numbers):
            for mode in modes:
                key = (MODEL, mode, run, task[1])
                if key in done:
                    continue
                print(f"\n##### {mode}, прогін {run}: {task[1]}")
                row = {"model": MODEL, "mode": mode, "run": run, "group": task[0],
                       "question": task[1], **measure(mode, task)}
                print("✓" if row["success"] else "✗", row["calls"], row["tokens"])
                results.append(row)
                with open(RUNS_FILE, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=1)


def summary_cells(rows):
    n, ok = len(rows), sum(r["success"] for r in rows)

    def mean(key):
        return sum(r[key] for r in rows) / n

    return (f"{ok}/{n} ({ok / n:.0%}) | {mean('steps'):.1f} | "
            f"{mean('calls'):.1f} | {mean('tokens'):.0f}")


def write_report():
    rows = [r for r in load_runs() if r["model"] == MODEL]
    if not rows:
        raise SystemExit(f"Немає результатів для моделі {MODEL}")
    # Saved answers are graded again, so a changed criterion needs no new calls.
    for r in rows:
        r["success"] = is_success(r["question"], r["answer"])
    head = "Успіх | Сер. кроків | Сер. викликів моделі | Сер. токенів"
    lines = [
        "# Порівняння ReAct і Plan-and-Execute", "",
        f"- Модель: `{MODEL}`",
        f"- Завдань: {len(TASKS)}; прогонів: " + ", ".join(
            f"{mode} — {max(r['run'] for r in rows if r['mode'] == mode)}"
            for mode in MODES),
        "- Успіх: усі ключові слова є у відповіді", "",
        "## Загальний результат", "",
        f"| Підхід | {head} |", "|---|---|---|---|---|",
    ]
    for mode in MODES:
        lines.append(f"| {mode} | {summary_cells([r for r in rows if r['mode'] == mode])} |")
    lines += ["", "## За довжиною завдань", "",
              f"| Завдання | Підхід | {head} |", "|---|---|---|---|---|---|"]
    for group, name in (("коротке", "короткі"), ("довге", "довгі")):
        for mode in MODES:
            part = [r for r in rows if r["group"] == group and r["mode"] == mode]
            lines.append(f"| {name} | {mode} | {summary_cells(part)} |")
    lines += ["", "## За завданнями", "",
              f"| № | Завдання | Підхід | {head} |", "|---|---|---|---|---|---|---|"]
    chains = ["# Журнали виконання завдань агентом служби доставки їжі"]
    for i, (_, question, _) in enumerate(TASKS, 1):
        chains.append(f"\n## Завдання {i}\n\n**Запит:** {question}")
        for mode in MODES:
            part = [r for r in rows if r["question"] == question and r["mode"] == mode]
            lines.append(f"| {i} | {question} | {mode} | {summary_cells(part)} |")
            chains.append(f"\n### {mode}\n\n```text\n{part[0]['log']}\n```")
    model_name = MODEL.split("/")[-1]
    for name, content in (("evaluation", lines), ("delivery_chains", chains)):
        path = os.path.join(RESULTS_DIR, f"{name}_{model_name}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(content) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Порівняння ReAct і Plan-and-Execute")
    parser.add_argument("--runs", type=int, default=2, help="кількість прогонів")
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES),
                        help="які режими запускати")
    parser.add_argument("--report", action="store_true", help="лише перебудувати звіт")
    parser.add_argument("--tasks", type=int, nargs="+", metavar="N",
                        choices=range(1, len(TASKS) + 1),
                        help="номери завдань; звіт при цьому не формується")
    args = parser.parse_args()
    if not args.report:
        evaluate(args.runs, args.tasks or range(1, len(TASKS) + 1),
                 args.modes)
    if args.report or not args.tasks:
        write_report()
