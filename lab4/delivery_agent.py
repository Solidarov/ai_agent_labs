"""Food delivery agent with long-term memory, ReAct and Plan-and-Execute modes.

Usage:
    python lab4/delivery_agent.py                    # chat, ReAct
    python lab4/delivery_agent.py --plan             # chat, Plan-and-Execute
    python lab4/delivery_agent.py [--plan] "запит"   # a single task
"""

import json
import re
import sys

from llm import llm
from memory import recall, remember
from react import build_system, chat, run_react

PLAN_MAX_STEPS = 4
STEP_MAX_STEPS = 4

RESTAURANTS = {
    1: {
        "name": "Піцерія «Везувій»",
        "cuisine": "італійська",
        "distance_km": 3.5,
        "dishes": {
            "Маргарита": {"price": 189, "portions": 5},
            "Чотири сири": {"price": 245, "portions": 0},
            "Діабола": {"price": 229, "portions": 2},
        },
    },
    2: {
        "name": "Суші-бар «Сакура»",
        "cuisine": "японська, суші",
        "distance_km": 7.0,
        "dishes": {
            "Філадельфія рол": {"price": 320, "portions": 4},
            "Каліфорнія рол": {"price": 270, "portions": 0},
        },
    },
    3: {
        "name": "Корчма «Смачна хата»",
        "cuisine": "українська",
        "distance_km": 2.0,
        "dishes": {
            "Борщ з пампушками": {"price": 135, "portions": 10},
            "Вареники з картоплею": {"price": 110, "portions": 6},
            "Деруни": {"price": 120, "portions": 0},
        },
    },
    4: {
        "name": "Бургерна «Гриль Хаус»",
        "cuisine": "американська, бургери",
        "distance_km": 5.0,
        "dishes": {
            "Чізбургер": {"price": 199, "portions": 8},
            "Бургер з беконом": {"price": 239, "portions": 3},
        },
    },
    5: {
        "name": "Ресторан «Тбілісо»",
        "cuisine": "грузинська",
        "distance_km": 4.2,
        "dishes": {
            "Хачапурі по-аджарськи": {"price": 210, "portions": 0},
            "Хінкалі": {"price": 160, "portions": 12},
        },
    },
    6: {
        "name": "Веганське кафе «Зелений лист»",
        "cuisine": "веганська",
        "distance_km": 6.5,
        "dishes": {
            "Боул з кіноа": {"price": 175, "portions": 4},
            "Веган-бургер": {"price": 205, "portions": 0},
        },
    },
}


def _find_dish(restaurant_id, dish):
    restaurant_id = int(restaurant_id)
    if restaurant_id not in RESTAURANTS:
        return None, None, {"error": "Ресторану з таким id не існує"}
    r = RESTAURANTS[restaurant_id]
    for name in r["dishes"]:
        if name.lower() == str(dish).strip().lower():
            return r, name, None
    return r, None, {"error": f"Страви «{dish}» немає в меню «{r['name']}»"}


def find_restaurant(query):
    q = str(query).lower()
    found = [
        {
            "id": i,
            "name": r["name"],
            "cuisine": r["cuisine"],
            "distance_km": r["distance_km"],
        }
        for i, r in RESTAURANTS.items()
        if q in r["name"].lower() or q in r["cuisine"].lower()
    ]
    if found:
        return found
    return {"error": "Ресторанів за запитом не знайдено"}


def get_dish_price(restaurant_id, dish):
    r, name, err = _find_dish(restaurant_id, dish)
    if err:
        return err
    return {
        "restaurant_id": int(restaurant_id),
        "dish": name,
        "price_uah": r["dishes"][name]["price"],
    }


def calc_delivery_time(distance_km, prep_min=15):
    distance_km, prep_min = float(distance_km), float(prep_min)
    if distance_km < 0 or prep_min < 0:
        return {"error": "Відстань і час приготування не можуть бути від'ємними"}
    return {"minutes": round(prep_min + distance_km / 20 * 60)}


def place_order(restaurant_id, dish, quantity=1):
    r, name, err = _find_dish(restaurant_id, dish)
    if err:
        return err
    quantity = int(quantity)
    if quantity <= 0:
        return {"error": "Кількість має бути більшою за нуль"}
    item = r["dishes"][name]
    if item["portions"] < quantity:
        return {
            "error": f"Немає достатньої кількості порцій «{name}»: "
            f"доступно {item['portions']}"
        }
    answer = input(f"Замовити {quantity} × «{name}» з «{r['name']}»? [y/N] ")
    if answer.strip().lower() != "y":
        return {"error": "Користувач відхилив замовлення"}
    item["portions"] -= quantity
    return {
        "status": "ordered",
        "dish": name,
        "quantity": quantity,
        "total_uah": item["price"] * quantity,
        "portions_left": item["portions"],
    }


TOOLS = {
    "find_restaurant": find_restaurant,
    "get_dish_price": get_dish_price,
    "calc_delivery_time": calc_delivery_time,
    "place_order": place_order,
    "remember": remember,
    "recall": recall,
}

TOOL_DOCS = {
    "find_restaurant": """\
find_restaurant(query: str) — пошук ресторанів за частиною назви або типом
  кухні; повертає id, name, cuisine, distance_km. Меню й цін не показує. Шукає
  точний збіг частини слова, тому пиши запит у називному відмінку.""",
    "get_dish_price": """\
get_dish_price(restaurant_id: int, dish: str) — ціна страви в гривнях у
  ресторані (id дає find_restaurant); dish — назва страви в називному відмінку.""",
    "calc_delivery_time": """\
calc_delivery_time(distance_km: float, prep_min: float = 15) — час доставки в
  хвилинах: приготування плюс дорога (distance_km дає find_restaurant).""",
    "place_order": """\
place_order(restaurant_id: int, dish: str, quantity: int = 1) — оформлює
  замовлення. Викликай лише тоді, коли користувач явно просить замовити;
  підтвердження інструмент питає сам.""",
    "remember": """\
remember(fact: str, importance: int) — зберігає факт про користувача назавжди.
  Один виклик — один факт. У тексті вживай слово «користувач» і називай, чого
  стосується факт, напр.:
  «Ім'я користувача, як звати: Олена». importance завжди визначай сам від 1 до
  10: 1 — дрібниця, 10 — критично важливе (напр., алергія).""",
    "recall": """\
recall(query: str, k: int = 3) — шукає збережені факти про користувача за
  ключовими словами, напр.: «ім'я звати», «адреса доставки». Щоб отримати все,
  що відомо про користувача, шукай «користувач» з k = 10.""",
}

RULES = """Не вигадуй даних: факти про ресторани, ціни й час доставки бери лише з
інструментів. Якщо користувач повідомляє факт про себе (ім'я, адресу доставки,
вподобання), збережи його інструментом remember. Перед відповіддю на особисте
запитання шукай факт інструментом recall. Для завдань, які не стосуються самого
користувача, ці два інструменти не потрібні."""

PLANNER_SYSTEM = """Ти складаєш план для помічника служби доставки їжі. Розбий
завдання на 2–4 кроки й поверни лише JSON-масив рядків. Кожен крок формулюй
словами, без викликів функцій, і так, щоб він був зрозумілий окремо від завдання:
називай конкретні ресторани, страви та числа. Не додавай крок із підсумковою
відповіддю: її сформулюють окремо. Помічник має такі інструменти:
"""

SUMMARY_SYSTEM = """Ти — помічник служби доставки їжі. Дай коротку остаточну
відповідь українською на запитання користувача лише за наведеними результатами
кроків. Не вигадуй даних."""


def tool_doc(tools):
    return "\n".join(TOOL_DOCS[name] for name in tools)


def react(question, context="", tools=TOOLS, **kwargs):
    system = build_system(
        "Ти — помічник служби доставки їжі.", tool_doc(tools), RULES
    )
    return run_react(question, tools, system, context, **kwargs)


def make_plan(question, context="", tools=TOOLS):
    """Ask the model for a list of steps; fall back to the task itself."""
    text = llm(
        [("user", f"{context}Завдання: {question}")], PLANNER_SYSTEM + tool_doc(tools)
    )
    m = re.search(r"\[.*\]", text, re.S)
    try:
        steps = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        steps = []
    steps = [s.strip() for s in steps if isinstance(s, str) and s.strip()]
    return steps[:PLAN_MAX_STEPS] or [question]


def run_plan(question, context="", tools=TOOLS):
    """Plan-and-Execute: return (answer, total number of ReAct steps)."""
    plan = make_plan(question, context, tools)
    print("План:")
    for i, step in enumerate(plan, 1):
        print(f"  {i}. {step}")
    done, total_steps = [], 0
    for i, step in enumerate(plan, 1):
        print(f"=== крок плану {i}: {step}")
        ctx = "Результати кроків:\n" + "\n".join(done) + "\n\n" if done else ""
        answer, steps = react(step, ctx, tools, max_steps=STEP_MAX_STEPS)
        total_steps += steps
        done.append(f"- {step}: {answer}")
    results = "\n".join(done)
    answer = llm(
        [("user", f"{context}Запитання: {question}\n\nРезультати кроків:\n{results}")],
        SUMMARY_SYSTEM,
    ).strip()
    print(f"=== підсумок\n{answer}")
    return answer, total_steps


if __name__ == "__main__":
    args = sys.argv[1:]
    solve = react
    if "--plan" in args:
        args.remove("--plan")
        solve = run_plan
    if args:
        print(solve(" ".join(args))[0])
    else:
        chat(solve)
