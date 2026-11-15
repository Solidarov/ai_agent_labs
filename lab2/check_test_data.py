"""Validate the evaluation test set (step 4) and write results/step4_test_set.md.

For every item in test_data.TESTS it checks:
  * the key phrase occurs in the expected source file;
  * the key phrase does NOT occur in the question itself;
  * the phrase fits entirely into at least one chunk produced by split_text
    for (300, 45), (600, 100) and (800, 120) (chunk-boundary safety);
and reports how many times the phrase occurs in the whole corpus.

Optionally (no LLM, embeddings only) it previews vector-search hit@3 on the
existing 600/100 collection "docs". Use --no-preview to skip it.

Exit code is non-zero if any item violates the rules above.
Run from the repo root or from lab2/:  python lab2/check_test_data.py
"""

import os
import sys
from collections import Counter

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LAB_DIR)

from test_data import (BASE_TESTS, IN_CORPUS_QUESTIONS, NEAR_TOPIC_QUESTIONS,  # noqa: E402
                       OFF_TOPIC_QUESTIONS, TESTS, _norm, contains_phrase)
from rag import split_text  # noqa: E402  (cheap: rag loads models lazily)

DOCS_DIR = os.path.join(LAB_DIR, "docs")
RESULTS_PATH = os.path.join(LAB_DIR, "results", "step4_test_set.md")
CHUNK_CONFIGS = [(300, 45), (600, 100), (800, 120)]


def load_docs():
    docs = {}
    for name in sorted(os.listdir(DOCS_DIR)):
        if name.endswith(".txt"):
            with open(os.path.join(DOCS_DIR, name), encoding="utf-8") as f:
                docs[name] = f.read()
    return docs


def count_occurrences(text, phrase):
    return _norm(text).count(_norm(phrase))


def preview_hits():
    """Vector-search hit@3 on collection 'docs' (600/100). No LLM calls."""
    try:
        import rag
        out = {}
        for t in TESTS:
            hits = rag.search(t["question"], k=3, collection_name="docs")
            rank = next((i + 1 for i, h in enumerate(hits)
                         if contains_phrase(h["text"], t["phrase"])), None)
            out[t["id"]] = (rank, [f'{h["source"]}#{h["chunk"]}' for h in hits])
        return out
    except Exception as e:  # preview is informative only
        print(f"[preview skipped: {e}]")
        return None


def main():
    docs = load_docs()
    chunks = {(name, cs, ov): split_text(text, cs, ov)
              for name, text in docs.items() for cs, ov in CHUNK_CONFIGS}

    rows, errors = [], []
    ids = [t["id"] for t in TESTS]
    if len(set(ids)) != len(ids):
        errors.append("duplicate ids")
    for t in TESTS:
        src, phrase = t["source"], t["phrase"]
        if src not in docs:
            errors.append(f'{t["id"]}: unknown source {src}')
            continue
        in_src = count_occurrences(docs[src], phrase)
        per_file = {n: count_occurrences(x, phrase) for n, x in docs.items()}
        total = sum(per_file.values())
        other = {n: c for n, c in per_file.items() if c and n != src}
        in_q = contains_phrase(t["question"], phrase)
        chunk_ids = {}
        for cs, ov in CHUNK_CONFIGS:
            chunk_ids[cs] = [i for i, c in enumerate(chunks[(src, cs, ov)])
                             if contains_phrase(c, phrase)]
        if in_src == 0:
            errors.append(f'{t["id"]}: phrase "{phrase}" not in {src}')
        if in_q:
            errors.append(f'{t["id"]}: phrase "{phrase}" is in the question')
        for cs, lst in chunk_ids.items():
            if not lst:
                errors.append(f'{t["id"]}: phrase not inside any chunk @{cs}')
        if t["type"] not in ("paraphrase", "exact"):
            errors.append(f'{t["id"]}: bad type {t["type"]}')
        rows.append({**t, "in_src": in_src, "total": total, "other": other,
                     "in_q": in_q, "chunks": chunk_ids})

    preview = None if "--no-preview" in sys.argv else preview_hits()

    # ---------- console table ----------
    print(f'{"id":4} {"type":10} {"source":26} {"phrase":16} {"src":>3} {"all":>3} '
          f'{"in_q":5} {"@300":10} {"@600":8} {"@800":8} {"hit@3":5}')
    for r in rows:
        c = r["chunks"]
        hit = "-"
        if preview:
            rank = preview[r["id"]][0]
            hit = f"r{rank}" if rank else "MISS"
        print(f'{r["id"]:4} {r["type"]:10} {r["source"]:26} {r["phrase"]:16} '
              f'{r["in_src"]:>3} {r["total"]:>3} {str(r["in_q"]):5} '
              f'{",".join(map(str, c[300])):10} {",".join(map(str, c[600])):8} '
              f'{",".join(map(str, c[800])):8} {hit:5}')

    type_counts = Counter(t["type"] for t in TESTS)
    file_counts = Counter(t["source"] for t in TESTS)
    base_type_counts = Counter(t["type"] for t in BASE_TESTS)
    base_files = {t["source"] for t in BASE_TESTS}
    if base_files != set(docs):
        errors.append(f"BASE_TESTS miss files: {set(docs) - base_files}")
    print(f"\nTotal: {len(TESTS)}; types: {dict(type_counts)}; "
          f"BASE_TESTS types: {dict(base_type_counts)}")
    print("Per file:", dict(sorted(file_counts.items())))

    if preview:
        def recall(items):
            return sum(1 for t in items if preview[t["id"]][0]) / len(items)
        para = [t for t in TESTS if t["type"] == "paraphrase"]
        exact = [t for t in TESTS if t["type"] == "exact"]
        print(f"Preview hit@3 (600/100, vector): all {recall(TESTS):.2f}, "
              f"base {recall(BASE_TESTS):.2f}, paraphrase {recall(para):.2f}, "
              f"exact {recall(exact):.2f}")

    # ---------- markdown report ----------
    md = ["# Крок 4. Тестовий набір для оцінювання пошуку", "",
          "Критерій влучання (hit): пошук вважається влучним, якщо ключова фраза "
          "міститься (`contains_phrase`: без урахування регістру, з нормалізацією "
          "пробілів) хоча б в одному з top-k знайдених чанків. "
          "Recall@k — частка запитань із влучанням; MRR — середнє 1/rank "
          "першого чанка з фразою.", "",
          "Перші 10 запитань (q01–q10) — базовий набір `BASE_TESTS` (достатній "
          "рівень); усі 20 — розширений набір (високий рівень): `paraphrase` — "
          "запитання своїми словами, `exact` — з точними назвами/числами/термінами.",
          "",
          "Колонки: `occ` — кількість входжень фрази в усьому корпусі; "
          "`@300/@600/@800` — індекси чанків очікуваного файлу, що повністю "
          "містять фразу (розбиття 300/45, 600/100, 800/120)."
          + (" `hit@3 (600, preview)` — попередній вектор-пошук у колекції "
             "`docs` (лише інформативно; rN — ранг першого влучання)."
             if preview else ""), "",
          "| id | type | question | key phrase | source | occ | @300 | @600 | @800 |"
          + (" hit@3 (600, preview) |" if preview else ""),
          "|---|---|---|---|---|---|---|---|---|" + ("---|" if preview else "")]
    for r in rows:
        c = r["chunks"]
        line = (f'| {r["id"]} | {r["type"]} | {r["question"]} | `{r["phrase"]}` | '
                f'{r["source"]} | {r["total"]} | {", ".join(map(str, c[300]))} | '
                f'{", ".join(map(str, c[600]))} | {", ".join(map(str, c[800]))} |')
        if preview:
            rank, got = preview[r["id"]]
            line += (f" r{rank} |" if rank else f" MISS ({', '.join(got)}) |")
        md.append(line)

    md += ["", "## Підсумок", "",
           f"- Усього запитань: {len(TESTS)} "
           f"(paraphrase: {type_counts['paraphrase']}, exact: {type_counts['exact']})",
           f"- BASE_TESTS: {len(BASE_TESTS)} (paraphrase: "
           f"{base_type_counts['paraphrase']}, exact: {base_type_counts['exact']}), "
           f"покривають усі {len(base_files)} файлів",
           "- За файлами: " + ", ".join(f"{k}: {v}" for k, v in sorted(file_counts.items()))]
    if preview:
        para = [t for t in TESTS if t["type"] == "paraphrase"]
        exact = [t for t in TESTS if t["type"] == "exact"]
        def rc(items):
            return sum(1 for t in items if preview[t["id"]][0])
        md.append(f"- Попередній hit@3 (вектор, 600/100): усього {rc(TESTS)}/{len(TESTS)}, "
                  f"BASE {rc(BASE_TESTS)}/{len(BASE_TESTS)}, paraphrase "
                  f"{rc(para)}/{len(para)}, exact {rc(exact)}/{len(exact)}")
    md += ["", "## Запитання для калібрування порогу відмови", "",
           "### У межах корпусу", ""] + [f"- {q}" for q in IN_CORPUS_QUESTIONS]
    md += ["", "### Поза темою", ""] + [f"- {q}" for q in OFF_TOPIC_QUESTIONS]
    md += ["", "### Близькі до теми, але без відповіді в корпусі", ""]
    md += [f"- {q}" for q in NEAR_TOPIC_QUESTIONS]
    md += ["", "## Валідація", "",
           "OK — усі перевірки пройдено." if not errors
           else "ПОМИЛКИ:\n" + "\n".join(f"- {e}" for e in errors), ""]

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nWrote {RESULTS_PATH}")

    multi = [r for r in rows if r["other"]]
    for r in multi:
        print(f'NOTE {r["id"]}: phrase also in {r["other"]}')
    if errors:
        print("\nVALIDATION FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("\nVALIDATION OK")


if __name__ == "__main__":
    main()
