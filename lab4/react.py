"""Text-based ReAct loop (Thought - Action - Observation) and console chat.

The model writes an action as plain text, the program parses it, runs the tool
and sends the result back as an Observation. Format errors, invalid JSON,
unknown tools and repeated actions are also reported as Observations, so the
model can correct itself.
"""

import json
import re

from llm import llm

MAX_STEPS = 8
HISTORY_TURNS = 4
STEP_LIMIT_ANSWER = "Ліміт кроків вичерпано."

ACTION_RE = re.compile(
    r"Action:\s*(\w+)\s*\n\s*Action Input:\s*(?:```(?:json)?\s*)?"
)
FINAL_RE = re.compile(r"Final Answer:\s*(.*)", re.S)

FORMAT_RULES = """Розв'язуй завдання крок за кроком у форматі:

Thought: що відомо і що робити далі
Action: назва_інструмента
Action Input: {"параметр": "значення"}

За один раз виконуй лише одну дію. Після Action Input ОБОВ'ЯЗКОВО зупинись:
результат (Observation) надішле система. Коли відповідь готова, напиши:

Thought: підсумок міркувань
Final Answer: відповідь українською
"""


def build_system(role, tool_doc, rules):
    return f"{role}\n{FORMAT_RULES}\nДоступні інструменти:\n{tool_doc}\n\n{rules}"


def parse(text):
    """Split the model response into its type and content.

    Returns ("action", name, args, text up to the end of the action),
    ("final", answer) or ("error", reason).
    """
    action = ACTION_RE.search(text)
    final = FINAL_RE.search(text)
    if final and (not action or final.start() < action.start()):
        return "final", final.group(1).strip()
    if not action:
        return (
            "error",
            "Порушено формат відповіді. Напиши або Action та Action Input, "
            "або Final Answer.",
        )
    try:
        # raw_decode stops at the end of the object, so nested braces are fine.
        args, end = json.JSONDecoder().raw_decode(text, action.end())
    except json.JSONDecodeError as e:
        return "error", f"Невалідний JSON в Action Input: {e.msg}. Виправ і повтори дію."
    if not isinstance(args, dict):
        return "error", "Action Input має бути JSON-об'єктом з іменованими параметрами."
    return "action", action.group(1), args, text[:end]


def call_tool(tools, name, args):
    if name not in tools:
        return {
            "error": f"Невідомий інструмент: {name}. Доступні: {', '.join(tools)}"
        }
    try:
        return tools[name](**args)
    except Exception as e:
        return {"error": f"Некоректний виклик {name}: {e}"}


def run_react(question, tools, system, context="", max_steps=MAX_STEPS):
    """Solve the task and return (answer, number of steps)."""
    messages = [("user", f"{context}Завдання: {question}")]
    previous = None
    for step in range(1, max_steps + 1):
        text = llm(messages, system, stop=["Observation:"]).strip()
        print(f"--- крок {step}\n{text or '(порожня відповідь)'}")
        kind, *rest = parse(text)
        if kind == "action":
            # Only the first action is executed. Anything after it (more actions,
            # made-up results) must not get into the history as if it happened.
            executed = rest.pop()
            if executed != text:
                print("[текст після першої дії відкинуто]")
            text = executed
        if kind == "final":
            return rest[0], step
        if kind == "error":
            obs = {"error": rest[0]}
        elif rest == previous:
            obs = {
                "error": "Ця дія з тими самими аргументами щойно виконувалась. "
                "Зміни підхід або заверши відповіддю Final Answer."
            }
        else:
            previous = rest
            obs = call_tool(tools, *rest)
        obs_text = "Observation: " + json.dumps(obs, ensure_ascii=False)
        print(obs_text)
        messages.append(("model", text or "(порожня відповідь)"))
        messages.append(("user", obs_text))
    return STEP_LIMIT_ANSWER, max_steps


def history_context(history):
    """Short-term memory: the last few exchanges as text for the first message."""
    if not history:
        return ""
    turns = "\n".join(
        f"Користувач: {q}\nАгент: {a}" for q, a in history[-HISTORY_TURNS:]
    )
    return f"Попередня розмова:\n{turns}\n\n"


def chat(answer_fn):
    """Console chat; answer_fn(question, context) returns (answer, steps)."""
    history = []
    while True:
        try:
            question = input("Ви: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in ("", "exit"):
            break
        answer, _ = answer_fn(question, history_context(history))
        print("Агент:", answer)
        history.append((question, answer))
