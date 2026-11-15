"""Console RAG chat over the "Основи здорового харчування" documents.

A `while True` loop reads the user's question, retrieves relevant chunks from
the Chroma collection, asks the Gemini LLM to answer only from them (one
stateless call per question, see rag.answer) and prints the answer followed by
the list of used sources. Questions whose best chunk is below the similarity
threshold are refused without calling the LLM. The rich-based layout (header
panel, history re-render, spinner, /info panel) follows the lab 1 chat.
"""

import os
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

import rag

console = Console()

TITLE = "RAG-чат: основи здорового харчування"
HELP = (
    "Команди: /info, /method vector|hybrid, /source <файл.txt> | off, "
    "/k <1-10>, /help, exit"
)
EXIT_COMMANDS = ("exit", "quit", "вихід")
METHODS = ("vector", "hybrid")
METHOD_NAMES = {"vector": "векторний", "hybrid": "гібридний (вектор + BM25, RRF)"}
K_MIN, K_MAX = 1, 10


def clear_screen():
    # Clearing only makes sense in an interactive terminal; with redirected
    # output (pipe, file) the history is printed incrementally instead.
    if sys.stdout.isatty():
        os.system("cls" if os.name == "nt" else "clear")


def print_header():
    console.print(
        Panel(
            f"[bold cyan]{TITLE}[/bold cyan]\n[dim]{HELP}[/dim]",
            expand=False,
        )
    )


def collection_info(collection_name):
    """Return (number of chunks, sorted list of source files) of a collection."""
    data = rag.get_collection(collection_name).get(include=["metadatas"])
    files = sorted({m["source"] for m in data["metadatas"]})
    return len(data["ids"]), files


def sources_table(hits, method, refused):
    """Rich table with the retrieved chunks (rank, file, chunk, similarity)."""
    title = (
        "Знайдені, але нерелевантні фрагменти" if refused
        else "Використані джерела"
    )
    table = Table(title=title, title_justify="left", expand=False)
    table.add_column("#", justify="right")
    table.add_column("Файл")
    table.add_column("Чанк", justify="right")
    table.add_column("Косинус", justify="right")
    if method == "hybrid":
        table.add_column("RRF", justify="right")
        table.add_column("Ранг вектор/BM25", justify="center")
    for i, h in enumerate(hits, 1):
        row = [str(i), h["source"], str(h["chunk"])]
        if method == "hybrid":
            ranks = h["ranks"]
            row += [
                f"{h['vector_score']:.3f}",
                f"{h['score']:.4f}",
                f"{ranks['vector'] or '—'}/{ranks['bm25'] or '—'}",
            ]
        else:
            row.append(f"{h['score']:.3f}")
        table.add_row(*row)
    return table


def render_answer(item):
    """Print an assistant answer together with its sources."""
    console.print("\n[bold magenta]Асистент:[/bold magenta]")
    console.print(Markdown(item["text"]))
    hits = item["hits"]
    if item["refused"]:
        if hits:
            console.print(
                f"[bold red]Відмова:[/bold red] найкраща подібність "
                f"{item['best']:.3f} < порога {item['threshold']:.3f}, "
                "LLM не викликалась"
            )
        else:
            console.print(
                "[bold red]Відмова:[/bold red] фрагментів не знайдено, "
                "LLM не викликалась"
            )
    meta = f"метод: {METHOD_NAMES[item['method']]}, k={item['k']}"
    if item["source"]:
        meta += f", фільтр: {item['source']}"
    console.print(f"[dim]{meta}[/dim]")
    if hits:
        console.print(sources_table(hits, item["method"], item["refused"]))
    else:
        console.print("[dim]Джерела: немає[/dim]")


def render_item(sender, msg):
    if sender == "You":
        console.print(f"\n[bold green]Ви:[/bold green] {msg}")
    elif sender == "System":
        console.print(f"\n[bold yellow]Система:[/bold yellow] {msg}")
    else:
        render_answer(msg)


def render_history(history, shown):
    """Re-render the conversation; returns the number of rendered items.

    In a terminal the screen is cleared and the whole history is printed again
    (like the lab 1 chat); otherwise only items not printed yet are added.
    """
    if sys.stdout.isatty():
        clear_screen()
        print_header()
        start = 0
    else:
        start = shown
    for sender, msg in history[start:]:
        # Without a terminal the typed text is already echoed after the prompt.
        if sender == "You" and not sys.stdin.isatty():
            continue
        render_item(sender, msg)
    return len(history)


def ask(prompt):
    """Prompt.ask wrapper; echoes the input when stdin is not typed in a terminal."""
    text = Prompt.ask(prompt)
    if not sys.stdin.isatty():
        console.print(text, markup=False, highlight=False)
    return text


def run_chat(method="vector", k=3, collection_name=rag.DEFAULT_COLLECTION):
    source = None
    history = []
    shown = 0
    threshold = rag.SCORE_THRESHOLD

    if not sys.stdout.isatty():
        print_header()

    while True:
        try:
            shown = render_history(history, shown)

            # Prompt user input
            user_input = ask("\n[bold green]Ви[/bold green]").strip()

            if not user_input:
                continue

            if user_input.lower() in EXIT_COMMANDS:
                console.print("\n[yellow]Завершення чату. До побачення![/yellow]")
                break

            if user_input.startswith("/"):
                history.append(("You", user_input))
                command, _, arg = user_input.partition(" ")
                arg = arg.strip()

                if command == "/info":
                    shown = render_history(history, shown)
                    n_chunks, files = collection_info(collection_name)
                    console.print(
                        Panel(
                            f"[bold cyan]LLM:[/bold cyan] {rag.MODEL}\n"
                            f"[bold cyan]Модель ембедингів:[/bold cyan] "
                            f"{rag.EMBED_MODEL_NAME}\n"
                            f"[bold cyan]Колекція:[/bold cyan] {collection_name} "
                            f"({n_chunks} чанків, {len(files)} файлів)\n"
                            f"[bold cyan]Метод пошуку:[/bold cyan] "
                            f"{METHOD_NAMES[method]}\n"
                            f"[bold cyan]k:[/bold cyan] {k}\n"
                            f"[bold cyan]Поріг подібності:[/bold cyan] "
                            f"{threshold} (косинус, калібровано на "
                            f"{rag.DEFAULT_COLLECTION})\n"
                            f"[bold cyan]Фільтр за джерелом:[/bold cyan] "
                            f"{source or 'вимкнено'}\n"
                            f"[bold cyan]Історія розмови в LLM:[/bold cyan] "
                            "не передається (кожне запитання — окремий запит)",
                            title="[bold yellow]Поточна конфігурація[/bold yellow]",
                            expand=False,
                        )
                    )
                    ask("\n[dim]Натисніть Enter, щоб продовжити...[/dim]")
                    continue

                if command == "/help":
                    history.append(("System", HELP))
                elif command == "/method":
                    if arg in METHODS:
                        method = arg
                        history.append(
                            ("System", f"Метод пошуку: {METHOD_NAMES[method]}")
                        )
                    else:
                        history.append(
                            ("System", "Використання: /method vector|hybrid")
                        )
                elif command == "/source":
                    _, files = collection_info(collection_name)
                    if arg == "off":
                        source = None
                        history.append(("System", "Фільтр за джерелом вимкнено"))
                    elif arg in files:
                        source = arg
                        history.append(
                            ("System", f"Пошук лише у файлі {source}")
                        )
                    else:
                        history.append(
                            (
                                "System",
                                f"Невідомий файл: {arg or '(не вказано)'}. "
                                f"Доступні файли: {', '.join(files)}. "
                                "Вимкнути фільтр: /source off",
                            )
                        )
                elif command == "/k":
                    try:
                        value = int(arg)
                        if not K_MIN <= value <= K_MAX:
                            raise ValueError
                        k = value
                        history.append(("System", f"Кількість фрагментів k = {k}"))
                    except ValueError:
                        history.append(
                            (
                                "System",
                                f"Неправильне значення k. Використання: "
                                f"/k <{K_MIN}-{K_MAX}>",
                            )
                        )
                else:
                    history.append(
                        ("System", f"Невідома команда: {command}. {HELP}")
                    )
                continue

            history.append(("You", user_input))
            shown = render_history(history, shown)

            # Show status spinner while retrieving chunks and generating the answer
            try:
                with console.status(
                    "[bold yellow]Шукаю у документах…[/bold yellow]",
                    spinner="dots",
                ):
                    text, hits = rag.answer(
                        user_input,
                        k=k,
                        collection_name=collection_name,
                        source=source,
                        threshold=threshold,
                        method=method,
                    )
            except Exception as e:  # missing API key, network or API errors
                history.append(
                    ("System", f"Помилка: {type(e).__name__}: {e}")
                )
                continue

            history.append(
                (
                    "Assistant",
                    {
                        "text": text,
                        "hits": hits,
                        "method": method,
                        "k": k,
                        "source": source,
                        "threshold": threshold,
                        "best": rag.best_similarity(hits),
                        "refused": text == rag.REFUSAL and (
                            not hits or rag.best_similarity(hits) < threshold
                        ),
                    },
                )
            )

        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Сесію завершено.[/yellow]")
            sys.exit(0)
