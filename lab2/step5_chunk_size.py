"""Step 5: compare retrieval quality (Recall@3) for chunk sizes 300 and 800.

Each chunk size gets its own Chroma collection (docs_300, docs_800), so chunks
of different sizes never mix. The existing 600/100 collection "docs" is shown
as a reference column only. No LLM calls are made.

Run from the repo root or from lab2/:
    .venv/bin/python lab2/step5_chunk_size.py
Results are saved to lab2/results/step5_chunk_size.md.
"""

import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rag  # noqa: E402
from metrics import evaluate, recall_at_k, recall_from_rows  # noqa: E402
from test_data import BASE_TESTS, TESTS  # noqa: E402

K = 3
K_MAX = 5  # ranks are recorded within top-5 (for Recall@1/@3/@5)
TOKEN_LIMIT = 512  # max sequence length of multilingual-e5-small

# (chunk_size, overlap, collection, is_reference); overlap = 15% of size
CONFIGS = [
    (300, 45, "docs_300", False),
    (600, 100, "docs", True),
    (800, 120, "docs_800", False),
]
RESULTS_PATH = os.path.join(rag.LAB_DIR, "results", "step5_chunk_size.md")


def label(size, overlap, ref):
    return f"{size}/{overlap}" + (" (еталон)" if ref else "")


def make_search_fn(collection):
    return lambda question, k: rag.search(question, k=k, collection_name=collection)


def token_stats(texts):
    """Token counts (with the 'passage: ' prefix and special tokens)."""
    tok = rag.get_embedder().tokenizer
    counts = [len(tok(rag.DOC_PREFIX + t)["input_ids"]) for t in texts]
    return max(counts), sum(counts) / len(counts), sum(c > TOKEN_LIMIT for c in counts)


def run_config(size, overlap, collection, ref):
    if not ref:
        n = rag.build_index(chunk_size=size, overlap=overlap, collection_name=collection)
        n_again = rag.build_index(chunk_size=size, overlap=overlap, collection_name=collection)
        assert n == n_again, (n, n_again)
    else:
        n = None
    coll = rag.get_collection(collection)
    count = coll.count()
    if n is not None:
        assert count == n, f"{collection}: count {count} != built {n}"
    texts = coll.get(include=["documents"])["documents"]

    search_fn = make_search_fn(collection)
    rows = evaluate(TESTS, search_fn, k=K_MAX)
    base_rows = [r for r in rows if r["id"] in {t["id"] for t in BASE_TESTS}]

    # Official number via the PDF-style loop; must agree with the ranks.
    r3_base = recall_at_k(BASE_TESTS, search_fn, k=K)
    r3_all = recall_at_k(TESTS, search_fn, k=K)
    assert abs(r3_base - recall_from_rows(base_rows, K)) < 1e-9
    assert abs(r3_all - recall_from_rows(rows, K)) < 1e-9

    tmax, tavg, over = token_stats(texts)
    return {
        "label": label(size, overlap, ref),
        "size": size,
        "overlap": overlap,
        "collection": collection,
        "ref": ref,
        "chunks": count,
        "avg_len": sum(map(len, texts)) / len(texts),
        "ctx3": sum(sum(r["lengths"][:K]) for r in rows) / len(rows),
        "r3_base": r3_base,
        "r3_all": r3_all,
        "r3_para": recall_from_rows([r for r in rows if r["type"] == "paraphrase"], K),
        "r3_exact": recall_from_rows([r for r in rows if r["type"] == "exact"], K),
        "r1": recall_from_rows(rows, 1),
        "r5": recall_from_rows(rows, 5),
        "tok_max": tmax,
        "tok_avg": tavg,
        "tok_over": over,
        "rows": {r["id"]: r for r in rows},
    }


def pct(x):
    return f"{x * 100:.0f}%"


def fmt_rank(row):
    return f"r{row['rank']}" if row["rank"] else "—"


def conclusion(by_size):
    """Ukrainian conclusion built from the measured numbers (see results table)."""
    s, m, b = by_size[300], by_size[600], by_size[800]
    nb = len(BASE_TESTS)
    na = len(TESTS)
    return (
        f"На базовому наборі Recall@3 становить {pct(s['r3_base'])} для чанків 300 "
        f"({round(s['r3_base'] * nb)}/{nb}) і {pct(b['r3_base'])} для 800 "
        f"({round(b['r3_base'] * nb)}/{nb}); на всіх {na} запитаннях — "
        f"{pct(s['r3_all'])} проти {pct(b['r3_all'])}, тобто більші чанки дали дещо "
        f"вищу повноту пошуку (еталон 600: {pct(m['r3_base'])} / {pct(m['r3_all'])}). "
        f"Дрібні чанки (300 симв., {s['chunks']} шт.) більш сфокусовані: у кількох запитаннях "
        f"вони ставлять потрібний фрагмент вище (q01 r{s['rows']['q01']['rank']} проти "
        f"r{b['rows']['q01']['rank']}, q19 r{s['rows']['q19']['rank']} проти "
        f"r{b['rows']['q19']['rank']}), і лише вони знайшли `4 ккал` "
        f"(q20, r{s['rows']['q20']['rank']}), "
        f"однак ключовий факт може відокремитися від контексту запитання: у q04 чанк про "
        f"моряків без свіжих овочів і фруктів знайдено першим, а слово «цингу» потрапило "
        f"вже в наступний чанк, тому запит промахнувся. "
        f"Великі чанки (800 симв., {b['chunks']} шт.) зберігають факт разом із його "
        f"оточенням (q04 r{b['rows']['q04']['rank']}, q16 r{b['rows']['q16']['rank']}), "
        f"але моделі передається в середньому {b['ctx3']:.0f} символів контексту проти "
        f"{s['ctx3']:.0f} — приблизно в {b['ctx3'] / s['ctx3']:.1f} раза більше тексту, "
        f"з якого значна частина є шумом для конкретного запитання. "
        f"Обмеження e5-small у 512 токенів не порушується: найдовший чанк на 800 символів "
        f"має {b['tok_max']} токенів разом із префіксом `passage: `, тож обрізання ембедингів "
        f"не відбувається. Отже, зі зростанням розміру чанка повнота пошуку на нашому корпусі "
        f"дещо зростає, а обсяг контексту — майже пропорційно розміру; різниця в 1 запитання "
        f"на наборі з 10–20 запитань невелика, тому розмір 600–800 символів є розумним "
        f"компромісом між повнотою та обсягом контексту."
    )


def main():
    results = [run_config(*c) for c in CONFIGS]
    by_size = {r["size"]: r for r in results}

    summary = [
        "| Конфігурація | Колекція | Чанків | Сер. довжина чанка, симв. | "
        "Сер. контекст @3, симв. | Recall@3 BASE (10) | Recall@3 усі (20) | "
        "paraphrase @3 | exact @3 | Recall@1 | Recall@5 | Макс. токенів |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        n_base = round(r["r3_base"] * len(BASE_TESTS))
        n_all = round(r["r3_all"] * len(TESTS))
        summary.append(
            f"| {r['label']} | `{r['collection']}` | {r['chunks']} | {r['avg_len']:.0f} | "
            f"{r['ctx3']:.0f} | {pct(r['r3_base'])} ({n_base}/{len(BASE_TESTS)}) | "
            f"{pct(r['r3_all'])} ({n_all}/{len(TESTS)}) | {pct(r['r3_para'])} | "
            f"{pct(r['r3_exact'])} | {pct(r['r1'])} | {pct(r['r5'])} | {r['tok_max']} |"
        )

    per_q = [
        "| id | type | key phrase | rank@300 | rank@600 (еталон) | rank@800 |",
        "|---|---|---|---|---|---|",
    ]
    diffs = []
    for t in TESTS:
        ranks = [fmt_rank(by_size[sz]["rows"][t["id"]]) for sz in (300, 600, 800)]
        per_q.append(f"| {t['id']} | {t['type']} | `{t['phrase']}` | " + " | ".join(ranks) + " |")
        if ranks[0] != ranks[2]:
            diffs.append(f"{t['id']} ({t['type']}, `{t['phrase']}`): 300 → {ranks[0]}, "
                         f"600 → {ranks[1]}, 800 → {ranks[2]}")

    tokens = [
        f"- {r['label']}: макс. {r['tok_max']} токенів, у середньому {r['tok_avg']:.0f}; "
        f"чанків понад {TOKEN_LIMIT}: {r['tok_over']}"
        for r in results
    ]

    print("\n".join(summary))
    print()
    print("\n".join(per_q))
    print("\nВідмінності 300 vs 800:\n" + ("\n".join(diffs) or "немає"))
    print("\nТокени (з префіксом 'passage: '):\n" + "\n".join(tokens))

    lines = [
        "# Крок 5. Порівняння розмірів чанка (Recall@3)",
        "",
        "## Налаштування",
        "",
        f"- Дата: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Модель ембедингів: `{rag.EMBED_MODEL_NAME}` (префікси `query: ` / `passage: `, "
        f"косинусна відстань, макс. довжина {TOKEN_LIMIT} токенів)",
        f"- k = {K}; ранги записано в межах top-{K_MAX} (для Recall@1 / Recall@5)",
        "- Конфігурації (розмір/перекриття → колекція): "
        + "; ".join(f"{r['size']}/{r['overlap']} → `{r['collection']}`"
                    + (" (еталон з кроку 3, не перебудовувалась)" if r["ref"] else "")
                    for r in results),
        "- Перекриття для 300 та 800 — 15% від розміру чанка",
        f"- Тестові набори: BASE_TESTS ({len(BASE_TESTS)} запитань, офіційний результат "
        f"достатнього рівня) та усі TESTS ({len(TESTS)} запитань)",
        "- Влучання: ключова фраза міститься хоча б в одному з top-k чанків "
        "(`contains_phrase`); LLM не викликається",
        "- «Сер. контекст @3» — середня за запитаннями сума довжин трьох знайдених "
        "чанків, тобто обсяг тексту, який отримала б модель",
        "",
        "## Підсумкова таблиця",
        "",
        *summary,
        "",
        "## Ранги за запитаннями",
        "",
        "rN — ранг першого чанка з ключовою фразою (у межах top-5), «—» — не знайдено в top-5.",
        "",
        *per_q,
        "",
        "Запитання, де результат 300 і 800 відрізняється:",
        "",
        *[f"- {d}" for d in diffs],
        "",
        f"## Перевірка обмеження {TOKEN_LIMIT} токенів",
        "",
        "Підраховано токенізатором моделі для всіх чанків колекції "
        "(з префіксом `passage: ` та службовими токенами):",
        "",
        *tokens,
        "",
        "## Висновок",
        "",
        conclusion(by_size),
        "",
    ]
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nРезультати збережено: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
