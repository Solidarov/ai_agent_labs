"""Entry point of the console RAG chat: parses options and starts the chat loop."""

import argparse

import rag
from chat_ui import METHODS, K_MAX, K_MIN, run_chat


def parse_args():
    parser = argparse.ArgumentParser(
        description="Консольний RAG-чат за документами про здорове харчування"
    )
    parser.add_argument("--method", choices=METHODS, default="vector",
                        help="метод пошуку (типово: vector)")
    parser.add_argument("--k", type=int, default=3,
                        help=f"кількість фрагментів контексту, {K_MIN}..{K_MAX} (типово: 3)")
    parser.add_argument("--collection", default=rag.DEFAULT_COLLECTION,
                        help=f"колекція Chroma (типово: {rag.DEFAULT_COLLECTION})")
    args = parser.parse_args()
    if not K_MIN <= args.k <= K_MAX:
        parser.error(f"--k має бути в межах {K_MIN}..{K_MAX}")
    return args


if __name__ == "__main__":
    args = parse_args()
    run_chat(method=args.method, k=args.k, collection_name=args.collection)
