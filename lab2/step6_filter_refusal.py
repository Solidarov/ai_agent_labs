"""Step 6: metadata filter by file name and refusal for unanswerable questions.

Part A -- calibrate the similarity threshold (no LLM): best score of the top
          chunk for in-corpus, off-topic and near-topic questions.
Part B -- metadata filter demo (no LLM): search with / without source=<file>.
Part C -- end-to-end refusal check through rag.answer (calls Gemini, <= 5 calls).

The working collection is "docs_800" (best in step 5); "docs" (600/100) is
reported for comparison in Part A only.

Run from the repo root or from lab2/:
    .venv/bin/python lab2/step6_filter_refusal.py            # all parts
    .venv/bin/python lab2/step6_filter_refusal.py --no-llm   # skip Part C
A full run saves the raw Part C (LLM) results to
lab2/results/step6_llm_results.json; with --no-llm they are reused from there,
so the report stays complete without new LLM calls.
The report is saved to lab2/results/step6_filter_refusal.md.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rag  # noqa: E402
from metrics import first_hit_rank, recall_at_k  # noqa: E402
from test_data import (  # noqa: E402
    IN_CORPUS_QUESTIONS,
    NEAR_TOPIC_QUESTIONS,
    OFF_TOPIC_QUESTIONS,
    TESTS,
    contains_phrase,
)

COLLECTION = "docs_800"
COMPARE = "docs"
K = 3
K_RANK = 10  # Part B: rank of the key phrase is also reported within top-10
RESULTS_PATH = os.path.join(rag.LAB_DIR, "results", "step6_filter_refusal.md")
PART_C_PATH = os.path.join(rag.LAB_DIR, "results", "step6_llm_results.json")
BY_ID = {t["id"]: t for t in TESTS}

# In-corpus group: IN_CORPUS_QUESTIONS plus all TESTS questions (deduplicated).
IN_CORPUS = list(dict.fromkeys(IN_CORPUS_QUESTIONS + [t["question"] for t in TESTS]))
GROUPS = [
    ("in-corpus", IN_CORPUS),
    ("off-topic", OFF_TOPIC_QUESTIONS),
    ("near-topic", NEAR_TOPIC_QUESTIONS),
]
GROUP_UA = {"in-corpus": "за корпусом", "off-topic": "стороння тема",
            "near-topic": "близька тема, відповіді немає"}


def best_score(question, collection):
    return rag.search(question, 1, collection_name=collection)[0]["score"]


def stats(scores):
    return min(scores), max(scores), sum(scores) / len(scores)


# ---------- Part A: threshold calibration ----------

def part_a():
    scores = {}  # (group, question) -> {collection: score}
    for coll in (COLLECTION, COMPARE):
        print(f"\n--- Калібрування: {coll} (score, запитання) ---")
        for group, qs in GROUPS:
            print(f"[{group}]")
            for q in qs:
                s = best_score(q, coll)
                print(round(s, 3), q)
                scores.setdefault((group, q), {})[coll] = s

    group_stats = {}
    for coll in (COLLECTION, COMPARE):
        for group, qs in GROUPS:
            group_stats[(coll, group)] = stats([scores[(group, q)][coll] for q in qs])

    in_min = group_stats[(COLLECTION, "in-corpus")][0]
    off_max = group_stats[(COLLECTION, "off-topic")][1]
    if off_max < in_min:
        threshold = round((off_max + in_min) / 2, 3)
        overlap = False
    else:
        # Ranges overlap: never refuse an in-corpus question, rely on the prompt.
        threshold = round(in_min - 0.001, 3)
        overlap = True

    if abs(threshold - rag.SCORE_THRESHOLD) > 1e-9:
        print(f"\nУВАГА: обраний поріг {threshold} != rag.SCORE_THRESHOLD "
              f"{rag.SCORE_THRESHOLD}; оновіть константу в rag.py")

    gate = {}
    for coll in (COLLECTION, COMPARE):
        for group, qs in GROUPS:
            refused = sum(scores[(group, q)][coll] < threshold for q in qs)
            gate[(coll, group)] = (refused, len(qs))
    return {"scores": scores, "stats": group_stats, "threshold": threshold,
            "overlap": overlap, "in_min": in_min, "off_max": off_max, "gate": gate}


# ---------- Part B: metadata filter ----------

FILTER_CASES = [  # (test id, source filter, note)
    ("q16", None, "без фільтра"),
    ("q16", "06_balanced_diet.txt", "правильний файл"),
    ("q20", None, "без фільтра"),
    ("q20", "01_proteins.txt", "правильний файл"),
    ("q19", None, "без фільтра"),
    ("q19", "05_fiber.txt", "правильний файл (top-3 вже з нього)"),
    ("q20", "07_mediterranean_diet.txt", "хибний файл"),
    ("q20", "99_missing.txt", "неіснуючий файл"),
]


def part_b():
    rows = []
    print(f"\n--- Фільтр за метаданими ({COLLECTION}, top-{K}) ---")
    for tid, src, note in FILTER_CASES:
        t = BY_ID[tid]
        hits = rag.search(t["question"], K, collection_name=COLLECTION, source=src)
        rank = first_hit_rank(hits, t["phrase"])
        rank10 = first_hit_rank(
            rag.search(t["question"], K_RANK, collection_name=COLLECTION, source=src),
            t["phrase"])
        rows.append({"id": tid, "source": src, "note": note, "phrase": t["phrase"],
                     "rank": rank, "rank10": rank10, "n": len(hits),
                     "hits": [(h["source"], h["chunk"], h["score"]) for h in hits]})
        print(f"{tid} source={src}: rank@{K}={rank}, rank@{K_RANK}={rank10}, hits=" +
              ", ".join(f"{s}#{c} {sc:.3f}" for s, c, sc in rows[-1]["hits"]))

    oracle = {}
    by_q = {t["question"]: t["source"] for t in TESTS}
    for coll in (COLLECTION, COMPARE):
        for k in (K, 5):
            plain = recall_at_k(
                TESTS, lambda q, kk, c=coll: rag.search(q, kk, collection_name=c), k)
            filt = recall_at_k(
                TESTS,
                lambda q, kk, c=coll: rag.search(q, kk, collection_name=c, source=by_q[q]),
                k,
            )
            oracle[(coll, k)] = (plain, filt)
            print(f"Recall@{k} {coll}: без фільтра {plain:.0%}, oracle-фільтр {filt:.0%}")
    return {"rows": rows, "oracle": oracle}


# ---------- Part C: end-to-end refusal (LLM) ----------

_DASHES = re.compile(r"[\u2010-\u2015\-]")
_NONWORD = re.compile(r"[^\w%]+")


def norm(s):
    """Lowercase, unify dashes, drop punctuation/whitespace (for loose matching)."""
    return _NONWORD.sub("", _DASHES.sub("-", s.lower()).replace("-", ""))


def is_refusal(text):
    return norm("немає інформації") in norm(text)


PART_C_CASES = [  # (kind, question, test id or None, source filter, threshold)
    ("off-topic", OFF_TOPIC_QUESTIONS[0], None, None, "default"),
    ("off-topic", OFF_TOPIC_QUESTIONS[1], None, None, "default"),
    ("near-topic", NEAR_TOPIC_QUESTIONS[0], None, None, None),
    ("near-topic", NEAR_TOPIC_QUESTIONS[1], None, None, None),
    ("in-corpus", BY_ID["q06"]["question"], "q06", None, "default"),
    ("in-corpus", BY_ID["q12"]["question"], "q12", None, "default"),
    ("filtered", BY_ID["q16"]["question"], "q16", "06_balanced_diet.txt", "default"),
]


def part_c():
    calls = {"n": 0}
    original = rag.generate

    def counting_generate(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    rag.generate = counting_generate
    rows = []
    try:
        for kind, q, tid, src, thr in PART_C_CASES:
            threshold = rag.SCORE_THRESHOLD if thr == "default" else thr
            before = calls["n"]
            text, hits = rag.answer(q, k=K, collection_name=COLLECTION,
                                    source=src, threshold=threshold)
            used_llm = calls["n"] > before
            best = hits[0]["score"] if hits else None
            row = {
                "kind": kind, "id": tid, "question": q, "source_filter": src,
                "threshold": threshold, "path": "LLM" if used_llm else "поріг",
                "score": best, "answer": text.strip(), "refused": is_refusal(text),
                "sources": [f"{h['source']}#{h['chunk']}" for h in hits],
                "phrase_in_answer": (norm(BY_ID[tid]["phrase"]) in norm(text)) if tid else None,
            }
            if kind == "near-topic":
                # Same question with the normal threshold: would the gate stop it?
                row["gate_default"] = best is not None and best < rag.SCORE_THRESHOLD
            rows.append(row)
            print(f"\n[{kind}] {q}\n  шлях: {row['path']}, best score: "
                  f"{best:.3f}, відмова: {row['refused']}\n  {text.strip()}")
    finally:
        rag.generate = original
    print(f"\nВикликів LLM у частині C: {calls['n']}")
    return {"rows": rows, "llm_calls": calls["n"],
            "date": f"{datetime.now():%Y-%m-%d %H:%M}"}


def load_previous_part_c():
    """Return the saved Part C results of the last full run, or None."""
    if not os.path.exists(PART_C_PATH):
        return None
    with open(PART_C_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_part_c(c):
    os.makedirs(os.path.dirname(PART_C_PATH), exist_ok=True)
    with open(PART_C_PATH, "w", encoding="utf-8") as f:
        json.dump(c, f, ensure_ascii=False, indent=2)
    print(f"Результати частини C збережено: {PART_C_PATH}")


# ---------- Report ----------

def fmt(x):
    return "—" if x is None else f"{x:.3f}"


def md_cell(s):
    return s.replace("|", "\\|").replace("\n", " ")


def conclusion(a, b, c):
    st = a["stats"]
    thr = a["threshold"]
    in_s, off_s, near_s = (st[(COLLECTION, g)] for g in ("in-corpus", "off-topic", "near-topic"))
    gin, goff, gnear = (a["gate"][(COLLECTION, g)] for g in ("in-corpus", "off-topic", "near-topic"))
    b16 = {(r["id"], r["source"]): r for r in b["rows"]}
    plain3, oracle3 = b["oracle"][(COLLECTION, K)]
    plain5, oracle5 = b["oracle"][(COLLECTION, 5)]

    def rk(tid, src, key="rank10"):
        r = b16[(tid, src)][key]
        return f"r{r}" if r else "—"
    parts = [
        f"На колекції `{COLLECTION}` найкращий чанк для запитань за корпусом має подібність "
        f"{in_s[0]:.3f}–{in_s[1]:.3f}, а для сторонніх тем — {off_s[0]:.3f}–{off_s[1]:.3f}, "
        f"тобто діапазони не перетинаються, але розрив дуже вузький "
        f"({a['off_max']:.3f}–{a['in_min']:.3f}), що підтверджує стиснення оцінок e5 у "
        f"діапазоні 0,7–0,9."
        if not a["overlap"] else
        f"На колекції `{COLLECTION}` діапазони подібності для запитань за корпусом "
        f"({in_s[0]:.3f}–{in_s[1]:.3f}) і сторонніх тем ({off_s[0]:.3f}–{off_s[1]:.3f}) "
        f"перетинаються, тому одного порога недостатньо.",
        f"Обрано поріг {thr:.3f} (середина розриву): він відсікає {goff[0]}/{goff[1]} "
        f"сторонніх запитань без звернення до LLM і помилково не відмовляє жодному з "
        f"{gin[1]} запитань за корпусом ({gin[0]} хибних відмов), хоча запас до "
        f"найнижчого з них становить лише {a['in_min'] - thr:.3f}.",
        f"Запитання на близькі теми, відповіді на які в документах немає, мають оцінки "
        f"{near_s[0]:.3f}–{near_s[1]:.3f} — всередині діапазону релевантних запитань, тому поріг "
        f"їх не зупиняє ({gnear[0]}/{gnear[1]}).",
    ]
    if c:
        near = [r for r in c["rows"] if r["kind"] == "near-topic"]
        ok_near = sum(r["refused"] for r in near)
        parts.append(
            f"Їх відхиляє другий захист — системна інструкція: у наскрізній перевірці модель "
            f"відмовилася у {ok_near}/{len(near)} таких випадках, тому потрібні обидва захисти: "
            f"поріг дешево відсікає явно сторонні запитання, а промпт — тематично близькі."
        )
    else:
        parts.append("Тому для них потрібен другий захист — інструкція відмови в системному "
                     "промпті (наскрізну перевірку з LLM не запускали).")
    parts.append(
        f"Фільтр за назвою файлу звужує пошук до одного документа і прибирає чанки-«конкуренти» "
        f"з інших файлів: для q16 ключова фраза піднялася з {rk('q16', None)} на "
        f"{rk('q16', '06_balanced_diet.txt')}, для q20 — з {rk('q20', None)} на "
        f"{rk('q20', '01_proteins.txt')} (у межах top-{K_RANK}, але все ще поза top-{K}); "
        f"«оракульний» фільтр дає Recall@{K} {plain3:.0%} → {oracle3:.0%} і Recall@5 "
        f"{plain5:.0%} → {oracle5:.0%}, тобто на нашому корпусі виграш невеликий, бо вектори "
        f"зазвичай і так знаходять правильний файл. Хибна назва файлу повертає лише чанки з "
        f"цього файлу з нижчими оцінками, а неіснуюча — порожній результат без помилки, тож "
        f"фільтр корисний, коли користувач знає, у якому документі шукати."
    )
    return " ".join(parts)


def write_report(a, b, c):
    thr = a["threshold"]
    lines = [
        "# Крок 6. Фільтрація за метаданими та відмова від відповіді",
        "",
        "## Налаштування",
        "",
        f"- Дата: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Робоча колекція: `{COLLECTION}` (800/120, найкраща за кроком 5); для порівняння "
        f"в частині A — `{COMPARE}` (600/100)",
        f"- Модель ембедингів: `{rag.EMBED_MODEL_NAME}`; LLM: `{rag.MODEL}`; k = {K}",
        f"- Поріг подібності: `SCORE_THRESHOLD = {rag.SCORE_THRESHOLD}` у `rag.py`",
        "- score = 1 − косинусна відстань найкращого (top-1) чанка",
        "- Зміни в `rag.py`: `search(..., source=None)` → `where={\"source\": source}`; "
        "`answer(..., source=None, threshold=SCORE_THRESHOLD)` повертає `REFUSAL` без "
        "виклику LLM, якщо нічого не знайдено або найкращий score < порога "
        "(`threshold=None` вимикає перевірку)",
        "",
        "## Частина A. Калібрування порога",
        "",
        f"| Група | Запитання | score `{COLLECTION}` | score `{COMPARE}` | < порога ({thr:.3f})? |",
        "|---|---|---|---|---|",
    ]
    for group, qs in GROUPS:
        for q in qs:
            s = a["scores"][(group, q)]
            lines.append(f"| {GROUP_UA[group]} | {md_cell(q)} | {s[COLLECTION]:.3f} | "
                         f"{s[COMPARE]:.3f} | {'так' if s[COLLECTION] < thr else 'ні'} |")
    lines += [
        "",
        "### Статистика груп",
        "",
        "| Колекція | Група | N | min | max | mean | Відмов порогом |",
        "|---|---|---|---|---|---|---|",
    ]
    for coll in (COLLECTION, COMPARE):
        for group, qs in GROUPS:
            mn, mx, mean = a["stats"][(coll, group)]
            r, n = a["gate"][(coll, group)]
            lines.append(f"| `{coll}` | {GROUP_UA[group]} | {len(qs)} | {mn:.3f} | {mx:.3f} | "
                         f"{mean:.3f} | {r}/{n} |")
    gin, goff, gnear = (a["gate"][(COLLECTION, g)] for g in ("in-corpus", "off-topic", "near-topic"))
    lines += [
        "",
        "### Обраний поріг",
        "",
        (f"- Розрив на `{COLLECTION}`: max(сторонні) = {a['off_max']:.3f} < min(за корпусом) = "
         f"{a['in_min']:.3f}; поріг = середина розриву, округлена до 3 знаків = **{thr:.3f}**."
         if not a["overlap"] else
         f"- Діапазони перетинаються (max сторонніх {a['off_max']:.3f} ≥ min за корпусом "
         f"{a['in_min']:.3f}); поріг = {thr:.3f}, щоб не відмовляти запитанням за корпусом."),
        f"- Лише порогом: хибних відмов для запитань за корпусом — {gin[0]}/{gin[1]}; "
        f"правильно відхилено сторонніх — {goff[0]}/{goff[1]}; близьких тем — "
        f"{gnear[0]}/{gnear[1]}.",
        "- Запитання на близькі теми лежать усередині діапазону релевантних, тому поріг їх не "
        "відсікає — для них потрібна інструкція відмови в системному промпті.",
        f"- Запас дуже малий ({a['in_min'] - thr:.3f} до найнижчого запитання за корпусом), тож "
        "поріг підібрано під цей корпус і цей набір запитань; при зміні корпусу або моделі його "
        "треба калібрувати заново.",
        "",
        f"## Частина B. Фільтр за назвою файлу (`{COLLECTION}`, top-{K})",
        "",
        f"| id | Фільтр source | Випадок | Ключова фраза | Ранг у top-{K} | Ранг у top-{K_RANK} | "
        f"Знайдено чанків (k={K}) | Результати top-{K} (файл#чанк score) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in b["rows"]:
        hits = "; ".join(f"{s}#{ch} {sc:.3f}" for s, ch, sc in r["hits"]) or "—"
        lines.append(f"| {r['id']} | {('`' + r['source'] + '`') if r['source'] else '—'} | "
                     f"{r['note']} | `{r['phrase']}` | {('r' + str(r['rank'])) if r['rank'] else '—'} | "
                     f"{('r' + str(r['rank10'])) if r['rank10'] else '—'} | "
                     f"{r['n']} | {hits} |")
    lines += [
        "",
        f"Recall на всіх TESTS ({len(TESTS)}) з «оракульним» фільтром "
        "(source = файл, у якому, за розміткою, є відповідь; це верхня межа, а не реальний "
        "сценарій — у реальному використанні файл обирає користувач):",
        "",
        "| Колекція | k | Без фільтра | Oracle-фільтр |",
        "|---|---|---|---|",
    ]
    for (coll, k), (plain, filt) in b["oracle"].items():
        lines.append(f"| `{coll}` | {k} | {plain:.0%} | {filt:.0%} |")
    lines += ["", "## Частина C. Наскрізна перевірка відмови (з LLM)", ""]
    if c:
        lines += [
            f"Запуск: {c['date']}; викликів LLM: **{c['llm_calls']}**. «Шлях» — хто сформував "
            "відповідь: «поріг» (відмова без LLM) або «LLM». Для близьких тем `answer` "
            "викликано з `threshold=None`, щоб перевірити саме промпт; стовпець «Поріг "
            f"{rag.SCORE_THRESHOLD} зупинив би?» показує, що сталося б зі звичайним порогом "
            "(score ≥ порога → той самий виклик LLM, тому окремо не повторювався).",
            "",
            "| Тип | Запитання | Фільтр | Поріг | Шлях | Best score | Відмова? | "
            f"Поріг {rag.SCORE_THRESHOLD} зупинив би? | Очікувано? | Відповідь | Джерела |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in c["rows"]:
            expected_refusal = r["kind"] in ("off-topic", "near-topic")
            ok = r["refused"] == expected_refusal
            if not expected_refusal and r["phrase_in_answer"] is not None:
                ok = ok and r["phrase_in_answer"]
            gate_col = ("так" if r["gate_default"] else "ні") if "gate_default" in r else "—"
            lines.append(
                f"| {r['kind']}{(' ' + r['id']) if r['id'] else ''} | {md_cell(r['question'])} | "
                f"{('`' + r['source_filter'] + '`') if r['source_filter'] else '—'} | "
                f"{'немає' if r['threshold'] is None else r['threshold']} | {r['path']} | "
                f"{fmt(r['score'])} | {'так' if r['refused'] else 'ні'} | {gate_col} | "
                f"{'так' if ok else 'НІ'} | {md_cell(r['answer'])} | {', '.join(r['sources'])} |"
            )
        lines += [
            "",
            "«Очікувано?»: для сторонніх і близьких тем — є відмова; для запитань за "
            "корпусом — немає відмови і ключова фраза (з нормалізацією тире/пробілів) є у відповіді.",
            "",
            "Сирі результати цієї частини: `results/step6_llm_results.json`.",
        ]
    else:
        lines.append("Не запускалася (`--no-llm`, попередніх результатів немає).")
    lines += ["", "## Висновок", "", conclusion(a, b, c), ""]
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nРезультати збережено: {RESULTS_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-llm", action="store_true",
                        help="skip Part C (reuse its previous results if present)")
    args = parser.parse_args()

    a = part_a()
    b = part_b()
    if args.no_llm:
        c = load_previous_part_c()
        print("\nЧастину C пропущено (--no-llm)"
              + ("; використано попередні результати" if c else ""))
    else:
        c = part_c()
        save_part_c(c)
    write_report(a, b, c)


if __name__ == "__main__":
    main()
