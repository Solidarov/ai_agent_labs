"""Step 7: lexical BM25 search, hybrid search (vector + BM25 via RRF) and
comparison of vector / BM25 / hybrid by Recall@3 and MRR@10.

Methods (all on the same Chroma collection, default docs_800):
    vector        -- rag.search (multilingual-e5-small, cosine)
    BM25          -- rag.search_bm25, tokenize() = \\w+ lowercased
    BM25 stem5/6  -- rag.search_bm25(stem=n): tokens cut to the first n letters
    hybrid        -- rag.search_hybrid: top-20 vector + top-20 BM25 fused by RRF
    hybrid stem   -- the same with BM25 on stemmed tokens (best n by BM25 MRR)

The secondary run on "docs" (600/100) is a robustness check. No LLM calls.

Run from the repo root or from lab2/:
    .venv/bin/python lab2/step7_hybrid.py [--collection docs_800]
Results are saved to lab2/results/step7_hybrid.md.
"""

import argparse
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rag  # noqa: E402
from metrics import evaluate, mrr, mrr_from_rows, recall_at_k, recall_from_rows  # noqa: E402
from test_data import TESTS, contains_phrase  # noqa: E402

K = 3
K_EVAL = 10  # ranks are recorded within top-10: MRR@10, Recall@1/3/5
STEMS = (5, 6)
CANDIDATES = 20
SECONDARY = "docs"
RESULTS_PATH = os.path.join(rag.LAB_DIR, "results", "step7_hybrid.md")


def make_methods(collection, best_n):
    """Ordered (key, label, search_fn) list; search_fn(question, k) -> hits."""
    methods = [
        ("vector", "векторний",
         lambda q, k: rag.search(q, k=k, collection_name=collection)),
        ("bm25", "BM25",
         lambda q, k: rag.search_bm25(q, k=k, collection_name=collection)),
    ]
    for n in STEMS:
        methods.append((f"bm25_s{n}", f"BM25 + усічення до {n} літер",
                        lambda q, k, n=n: rag.search_bm25(q, k=k, collection_name=collection,
                                                          stem=n)))
    methods.append(("hybrid", "гібридний (вектор + BM25, RRF)",
                    lambda q, k: rag.search_hybrid(q, k=k, collection_name=collection,
                                                   candidates=CANDIDATES)))
    if best_n is not None:
        methods.append(("hybrid_s", f"гібридний (вектор + BM25 усіч. {best_n}, RRF)",
                        lambda q, k: rag.search_hybrid(q, k=k, collection_name=collection,
                                                       stem=best_n, candidates=CANDIDATES)))
    return methods


def run_method(search_fn):
    rows = evaluate(TESTS, search_fn, k=K_EVAL)
    # Official numbers via the PDF-style loops must agree with the rows.
    assert abs(recall_at_k(TESTS, search_fn, k=K) - recall_from_rows(rows, K)) < 1e-9
    assert abs(mrr(TESTS, search_fn, k=K_EVAL) - mrr_from_rows(rows)) < 1e-9
    by_type = {}
    for typ in ("paraphrase", "exact"):
        sub = [r for r in rows if r["type"] == typ]
        by_type[typ] = (recall_from_rows(sub, K), mrr_from_rows(sub))
    return {
        "rows": {r["id"]: r for r in rows},
        "r1": recall_from_rows(rows, 1),
        "r3": recall_from_rows(rows, K),
        "r5": recall_from_rows(rows, 5),
        "mrr": mrr_from_rows(rows),
        "by_type": by_type,
    }


def run_all(collection):
    """Evaluate all methods on a collection; best stem n chosen by BM25 MRR, then R@3."""
    res = {}
    for key, lbl, fn in make_methods(collection, None):
        res[key] = {"label": lbl, **run_method(fn)}
    best_n = max(STEMS, key=lambda n: (res[f"bm25_s{n}"]["mrr"], res[f"bm25_s{n}"]["r3"], -n))
    key, lbl, fn = make_methods(collection, best_n)[-1]
    res[key] = {"label": lbl, **run_method(fn)}
    return res, best_n


def pct(x):
    return f"{x * 100:.0f}%"


def fmt_rank(row):
    return str(row["rank"]) if row["rank"] else "—"


def main_table(res, extra_marks=True):
    lines = ["| Метод | Recall@3 | MRR@10 |", "|---|---|---|"]
    for key in ("vector", "bm25", "hybrid"):
        r = res[key]
        lines.append(f"| {r['label']} | {pct(r['r3'])} | {r['mrr']:.3f} |")
    for key in [k for k in res if k not in ("vector", "bm25", "hybrid")]:
        r = res[key]
        mark = " *(дод.)*" if extra_marks else ""
        lines.append(f"| {r['label']}{mark} | {pct(r['r3'])} | {r['mrr']:.3f} |")
    return lines


def detail_table(res):
    lines = [
        "| Метод | Recall@1 | Recall@3 | Recall@5 | MRR@10 | paraphrase R@3 | "
        "paraphrase MRR | exact R@3 | exact MRR |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res.values():
        (pr, pm), (er, em) = r["by_type"]["paraphrase"], r["by_type"]["exact"]
        lines.append(f"| {r['label']} | {pct(r['r1'])} | {pct(r['r3'])} | {pct(r['r5'])} | "
                     f"{r['mrr']:.3f} | {pct(pr)} | {pm:.3f} | {pct(er)} | {em:.3f} |")
    return lines


def morphology_examples(collection, best_n, res, limit=3):
    """Real cases: question word forms that differ from the answer chunk's forms."""
    index = rag.get_bm25_index(collection)
    found = []
    for t in TESTS:
        # answer chunk = first chunk (by id order) of the source file with the phrase
        cands = [i for i, m in enumerate(index["metadatas"])
                 if m["source"] == t["source"] and contains_phrase(index["texts"][i], t["phrase"])]
        if not cands:
            continue
        i = cands[0]
        q_tok = list(dict.fromkeys(rag.tokenize(t["question"])))
        c_tok = set(rag.tokenize(index["texts"][i]))
        c_stem = set(rag.tokenize_stem(index["texts"][i], best_n))
        pairs = []
        for w in q_tok:
            if w in c_tok or w.isdigit() or len(w) <= best_n:
                continue
            if w[:best_n] in c_stem:
                forms = sorted({c for c in c_tok if c[:best_n] == w[:best_n]})
                pairs.append((w, forms))
        if pairs:
            found.append((t, index["ids"][i], pairs))
    def changed(item):
        qid = item[0]["id"]
        return res["bm25"]["rows"][qid]["rank"] != res[f"bm25_s{best_n}"]["rows"][qid]["rank"]

    # prefer cases where stemming changed the BM25 rank, then more differing forms
    found.sort(key=lambda x: (not changed(x), -len(x[2])))
    lines = []
    for t, cid, pairs in found[:limit]:
        raw = fmt_rank(res["bm25"]["rows"][t["id"]])
        st = fmt_rank(res[f"bm25_s{best_n}"]["rows"][t["id"]])
        shown = "; ".join(f"«{w}» → у чанку {', '.join('«' + f + '»' for f in forms)} "
                          f"(спільна основа `{w[:best_n]}`)" for w, forms in pairs)
        lines.append(f"- **{t['id']}** ({t['type']}) «{t['question']}» — чанк `{cid}`: {shown}. "
                     f"Ранг BM25: без усічення {raw}, з усіченням до {best_n} літер {st}.")
    return lines, len(found)


def rrf_demo(collection, qid, top=5):
    t = next(t for t in TESTS if t["id"] == qid)
    vec = rag.search(t["question"], k=CANDIDATES, collection_name=collection)
    vec_ids = [f"{h['source']}-{h['chunk']}" for h in vec]
    bm = rag.search_bm25(t["question"], k=CANDIDATES, collection_name=collection)
    bm_ids = [h["id"] for h in bm]
    fused = rag.rrf([vec_ids, bm_ids])
    texts = {h["id"]: h["text"] for h in bm}
    texts.update({f"{h['source']}-{h['chunk']}": h["text"] for h in vec})

    def mark(cid):
        return " ✓" if contains_phrase(texts[cid], t["phrase"]) else ""

    lines = [f"**{t['id']}** «{t['question']}» (ключова фраза `{t['phrase']}`, ✓ — чанк "
             f"її містить):", "",
             "| # | векторний (cos) | BM25 (score) | RRF (score) |",
             "|---|---|---|---|"]
    for p in range(top):
        v = f"`{vec_ids[p]}`{mark(vec_ids[p])} ({vec[p]['score']:.3f})" if p < len(vec) else ""
        b = f"`{bm_ids[p]}`{mark(bm_ids[p])} ({bm[p]['score']:.2f})" if p < len(bm) else ""
        f = (f"`{fused[p][0]}`{mark(fused[p][0])} ({fused[p][1]:.4f})"
             if p < len(fused) else "")
        lines.append(f"| {p + 1} | {v} | {b} | {f} |")
    return lines


def conclusion(res, best_n, sec):
    """Ukrainian conclusion built from the measured numbers (see the tables)."""
    v, b, h = res["vector"], res["bm25"], res["hybrid"]
    bs, hs = res[f"bm25_s{best_n}"], res["hybrid_s"]
    rows = lambda key, qid: fmt_rank(res[key]["rows"][qid])  # noqa: E731

    def typ(r, t, i):
        return r["by_type"][t][i]

    ranking = sorted(("vector", "bm25", "hybrid"), key=lambda k: (-res[k]["r3"], -res[k]["mrr"]))
    best = res[ranking[0]]
    lost = [t["id"] for t in TESTS if (h["rows"][t["id"]]["rank"] or 99) > (v["rows"][t["id"]]["rank"] or 99)]
    won = [t["id"] for t in TESTS if (h["rows"][t["id"]]["rank"] or 99) < (v["rows"][t["id"]]["rank"] or 99)]
    return (
        f"На робочій колекції `docs_800` найкращим виявився {best['label']} пошук: "
        f"векторний — Recall@3 {pct(v['r3'])}, MRR@10 {v['mrr']:.3f}; BM25 — {pct(b['r3'])}, "
        f"{b['mrr']:.3f}; гібридний — {pct(h['r3'])}, {h['mrr']:.3f}. "
        f"BM25 добре працює лише на exact-запитаннях з іменами, числами й термінами "
        f"(R@3 {pct(typ(b, 'exact', 0))}, MRR {typ(b, 'exact', 1):.3f}), але векторний пошук "
        f"на нашому корпусі там не гірший (R@3 {pct(typ(v, 'exact', 0))}, MRR "
        f"{typ(v, 'exact', 1):.3f}), а на перефразованих запитаннях BM25 сильно поступається "
        f"(R@3 {pct(typ(b, 'paraphrase', 0))} проти {pct(typ(v, 'paraphrase', 0))}, MRR "
        f"{typ(b, 'paraphrase', 1):.3f} проти {typ(v, 'paraphrase', 1):.3f}), бо в запитанні "
        f"інші слова, ніж у тексті. "
        f"Гібрид через RRF виграв у векторного пошуку лише в {len(won)} запитаннях "
        f"({', '.join(won) or '—'}; напр. q20 `4 ккал`: {rows('vector', 'q20')} → "
        f"{rows('hybrid', 'q20')}), але програв у {len(lost)} ({', '.join(lost) or '—'}): "
        f"коли BM25 не має потрібного чанка серед своїх top-{CANDIDATES} (q04, q10), чанки, присутні в обох списках, "
        f"набирають більший RRF-score, ніж векторний top-1, і відсувають його на позиції "
        f"{rows('hybrid', 'q04')} та {rows('hybrid', 'q10')}. "
        f"Усічення закінчень до {best_n} літер частково долає морфологію: на exact-запитаннях "
        f"MRR BM25 зростає з {typ(b, 'exact', 1):.3f} до {typ(bs, 'exact', 1):.3f}, на `docs` "
        f"загальний MRR BM25 — з {sec['bm25']['mrr']:.3f} до "
        f"{sec[f'bm25_s{best_n}']['mrr']:.3f}, проте на `docs_800` в цілому воно не допомагає "
        f"({b['mrr']:.3f} → {bs['mrr']:.3f}; гібрид {h['mrr']:.3f} → {hs['mrr']:.3f}), бо "
        f"короткі основи додають випадкових збігів на перефразованих запитаннях. "
        f"На `docs` (600) висновок той самий: векторний {pct(sec['vector']['r3'])} / "
        f"{sec['vector']['mrr']:.3f} проти гібридного {pct(sec['hybrid']['r3'])} / "
        f"{sec['hybrid']['mrr']:.3f}. "
        f"Тому для чат-застосунку (крок 8) обрано векторний пошук по `docs_800` з k = 3 і "
        f"порогом відмови {rag.SCORE_THRESHOLD}; гібрид (без усічення, top-{CANDIDATES} "
        f"кандидатів) залишено як опцію — він корисний для точних числових термінів, але на "
        f"нашому невеликому корпусі з якісною моделлю ембедингів загальної переваги не дає."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--collection", default="docs_800")
    args = ap.parse_args()
    coll = args.collection
    n_chunks = rag.get_collection(coll).count()
    assert n_chunks > 0, f"колекція {coll} порожня — спершу запустіть крок 5"

    res, best_n = run_all(coll)
    sec, sec_n = run_all(SECONDARY) if coll != SECONDARY else (None, None)

    per_q = ["| id | type | key phrase | вектор | BM25 | BM25 усіч. %d | гібрид | "
             "гібрид усіч. %d |" % (best_n, best_n), "|---|---|---|---|---|---|---|---|"]
    keys = ("vector", "bm25", f"bm25_s{best_n}", "hybrid", "hybrid_s")
    diffs = []
    for t in TESTS:
        ranks = [fmt_rank(res[k]["rows"][t["id"]]) for k in keys]
        per_q.append(f"| {t['id']} | {t['type']} | `{t['phrase']}` | " + " | ".join(ranks) + " |")
        if len(set(ranks)) > 1:
            diffs.append(f"{t['id']} ({t['type']}, `{t['phrase']}`): " + ", ".join(
                f"{res[k]['label']} → {r}" for k, r in zip(keys, ranks)))

    morph, n_morph = morphology_examples(coll, best_n, res)
    stem_tokens = [
        f"- `tokenize(\"{s}\")` → {rag.tokenize(s)}; "
        f"`tokenize_stem(n=5)` → {rag.tokenize_stem(s, 5)}; "
        f"`tokenize_stem(n=6)` → {rag.tokenize_stem(s, 6)}"
        for s in ("харчових волокон, харчові волокна", "жирів, жири, жирні кислоти",
                  "білок, білка, білки, білків")
    ]
    # RRF demo: the question where hybrid loses most vs vector and where it gains most
    def rank_or(r):
        return r["rank"] or K_EVAL + 1

    delta = {t["id"]: rank_or(res["hybrid"]["rows"][t["id"]]) - rank_or(res["vector"]["rows"][t["id"]])
             for t in TESTS}
    worst, best = max(delta, key=delta.get), min(delta, key=delta.get)
    demo_ids = [q for q in dict.fromkeys([worst, best]) if delta[q] != 0] or ["q02"]
    demos = []
    for qid in demo_ids:
        demos += rrf_demo(coll, qid) + [""]

    print("\n".join(main_table(res)))
    print()
    print("\n".join(detail_table(res)))
    print()
    print("\n".join(per_q))
    print("\n".join(diffs))
    print("\n".join(morph))
    if sec:
        print("\n".join(detail_table(sec)))

    lines = [
        "# Крок 7. Гібридний пошук: BM25 + векторний (RRF)",
        "",
        "## Налаштування",
        "",
        f"- Дата: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Робоча колекція: `{coll}` ({n_chunks} чанків); перевірка стійкості — `{SECONDARY}` "
        f"(600/100)",
        f"- Тестовий набір: TESTS, {len(TESTS)} запитань (10 paraphrase + 10 exact), "
        "без змін; LLM не викликається",
        "- Влучання: ключова фраза міститься в чанку (`contains_phrase`)",
        f"- Ранги записано в межах top-{K_EVAL}: **MRR@{K_EVAL}** = середнє 1/ранг першого чанка "
        f"з ключовою фразою (0, якщо його немає в top-{K_EVAL}); Recall@1/3/5 — з тих самих рангів "
        "(Recall@3 і MRR додатково перевірено циклами `recall_at_k` / `mrr`)",
        "- Векторний пошук: `rag.search` (`intfloat/multilingual-e5-small`, косинус)",
        "- BM25: `rank_bm25.BM25Okapi` над усіма чанками колекції; токенізація "
        "`re.findall(r\"\\w+\", text.lower())`; чанки з BM25-score ≤ 0 (жодного спільного "
        "слова) не повертаються",
        f"- Усічення: `tokenize_stem(text, n)` обрізає кожен токен до перших n літер; "
        f"перевірено n = {', '.join(map(str, STEMS))}, для гібрида взято n = **{best_n}** "
        "(краще MRR BM25)",
        f"- Гібрид: top-{CANDIDATES} векторного + top-{CANDIDATES} BM25 → RRF, "
        "score = Σ 1/(60 + позиція), позиції з 1",
        "",
        "## Головна таблиця (метод — Recall@3 — MRR)",
        "",
        *main_table(res),
        "",
        "*(дод.)* — додаткові варіанти з усіченням закінчень (не входять до трьох обов'язкових).",
        "",
        "## Детальні метрики",
        "",
        *detail_table(res),
        "",
        "## Ранги за запитаннями",
        "",
        f"Ранг першого чанка з ключовою фразою в межах top-{K_EVAL}; «—» — не знайдено.",
        "",
        *per_q,
        "",
        "Запитання, де методи розходяться:",
        "",
        *[f"- {d}" for d in diffs],
        "",
        "## Морфологія та усічення закінчень",
        "",
        "BM25 порівнює слова буквально, тому різні відмінкові форми одного слова для нього — "
        "різні терміни. Приклади токенізації:",
        "",
        *stem_tokens,
        "",
        "Слова, не довші за n літер, усічення не змінює (наприклад, «білок» / «білка» при n = 5 "
        "залишаються різними), а занадто коротка основа може злити різні слова "
        "(«жирів» і «жирні» при n = 3–4).",
        "",
        f"Реальні приклади з тестового набору (форма в запитанні відсутня в чанку з відповіддю, "
        f"але збігається після усічення до {best_n} літер; усього таких запитань: {n_morph}):",
        "",
        *morph,
        "",
        "## Перевірка RRF",
        "",
        "Гібрид без усічення: top-5 кожного списку та злиття (злиття рахується по повних "
        f"списках top-{CANDIDATES}). Перший приклад — де гібрид найбільше програє векторному "
        "пошуку, другий — де найбільше виграє.",
        "",
        *demos,
    ]
    if sec:
        lines += [
            f"## Перевірка стійкості: колекція `{SECONDARY}` (600/100)",
            "",
            f"Найкраще n для усічення на `{SECONDARY}`: {sec_n}.",
            "",
            *detail_table(sec),
            "",
        ]
    lines += [
        "## Примітка щодо відмови (крок 6)",
        "",
        "RRF-score гібрида (порядку 1/61 + 1/61 ≈ 0.033) не можна порівнювати з косинусною "
        f"подібністю, тому поріг `SCORE_THRESHOLD = {rag.SCORE_THRESHOLD}` з кроку 6 треба "
        "застосовувати до найкращої векторної подібності серед знайдених чанків "
        "(`vector_score`, який `search_hybrid` обчислює для кожного чанка, навіть якщо той "
        "прийшов лише з BM25), а не до RRF-score.",
        "",
        "## Висновок",
        "",
        conclusion(res, best_n, sec) if sec else "",
        "",
    ]
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nРезультати збережено: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
