"""Food delivery agent with manual Gemini function calling.

The model answers questions about restaurants, dish prices and delivery time
and places orders by calling local tools in a bounded loop. Running the module
compares tool-selection accuracy for detailed and short tool descriptions;
``--manual`` runs interactive order scenarios.
"""

import os
import re
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT_DIR, ".env"))

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_STEPS = 6
RUNS = 1
REQUEST_DELAY = 10
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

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
}


def call_tool(name, args):
    if name not in TOOLS:
        return {"error": f"Невідомий інструмент: {name}"}
    try:
        return TOOLS[name](**args)
    except Exception as e:
        return {"error": f"Некоректний виклик {name}: {e}"}


def decl(name, description, props, required):
    return types.FunctionDeclaration(
        name=name,
        description=description,
        parameters={"type": "object", "properties": props, "required": required},
    )


DECLARATIONS = [
    decl(
        "find_restaurant",
        "Шукає ресторани за частиною назви або типом кухні (піца, суші, "
        "грузинська, українська, бургери, веганська). Повертає список з id, "
        "назвою, кухнею та відстанню в км. Викликай першим, коли користувач "
        "називає ресторан чи кухню, бо id для інших інструментів беруться "
        "лише звідси. Не викликай для загальних питань про їжу.",
        {
            "query": {
                "type": "string",
                "description": "Слово з назви або кухні, напр.: «Сакура», «суші»",
            }
        },
        ["query"],
    ),
    decl(
        "get_dish_price",
        "Повертає ціну страви в гривнях у конкретному ресторані. "
        "restaurant_id бери тільки з результату find_restaurant. "
        "Викликай, коли питають про вартість страви.",
        {
            "restaurant_id": {
                "type": "integer",
                "description": "id ресторану з find_restaurant, напр.: 3",
            },
            "dish": {
                "type": "string",
                "description": "Назва страви, напр.: «Хінкалі»",
            },
        },
        ["restaurant_id", "dish"],
    ),
    decl(
        "calc_delivery_time",
        "Обчислює орієнтовний час доставки в хвилинах: приготування плюс "
        "дорога зі швидкістю 20 км/год. Якщо відстань названо явно — викликай "
        "одразу; якщо названо ресторан — спершу візьми distance_km з "
        "find_restaurant. Повертає {minutes}.",
        {
            "distance_km": {
                "type": "number",
                "description": "Відстань у км, напр.: 4.2",
            },
            "prep_min": {
                "type": "integer",
                "description": "Час приготування, хв; за замовчуванням 15",
            },
        },
        ["distance_km"],
    ),
    decl(
        "place_order",
        "Оформлює замовлення страви (змінює залишок порцій). Викликай лише "
        "тоді, коли користувач явно просить замовити; не викликай для питань "
        "про ціну чи наявність. restaurant_id бери тільки з find_restaurant. "
        "Перед оформленням інструмент сам питає підтвердження в користувача. "
        "Повертає статус, суму в грн і залишок порцій або помилку.",
        {
            "restaurant_id": {
                "type": "integer",
                "description": "id ресторану з find_restaurant",
            },
            "dish": {"type": "string", "description": "Назва страви"},
            "quantity": {
                "type": "integer",
                "description": "Кількість порцій, за замовчуванням 1",
            },
        },
        ["restaurant_id", "dish"],
    ),
]

DECLARATIONS_SHORT = [
    decl(
        "find_restaurant", "Шукає ресторан.", {"query": {"type": "string"}}, ["query"]
    ),
    decl(
        "get_dish_price",
        "Ціна страви.",
        {"restaurant_id": {"type": "integer"}, "dish": {"type": "string"}},
        ["restaurant_id", "dish"],
    ),
    decl(
        "calc_delivery_time",
        "Час доставки.",
        {"distance_km": {"type": "number"}, "prep_min": {"type": "integer"}},
        ["distance_km"],
    ),
    decl(
        "place_order",
        "Замовлення страви.",
        {
            "restaurant_id": {"type": "integer"},
            "dish": {"type": "string"},
            "quantity": {"type": "integer"},
        },
        ["restaurant_id", "dish"],
    ),
]

SYSTEM = (
    "Ти — помічник служби доставки їжі. Для відповідей про ресторани, ціни страв, "
    "час доставки й замовлення обов'язково використовуй інструменти, не вигадуй "
    "дані. Відповідай українською."
)


def make_config(decls):
    return types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=[types.Tool(function_declarations=decls)],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def generate_with_retry(contents, config, retries=3):
    for attempt in range(retries):
        try:
            time.sleep(REQUEST_DELAY)
            return client.models.generate_content(
                model=MODEL, contents=contents, config=config
            )
        except errors.APIError as e:
            if e.code == 503 and attempt < retries - 1:
                print("[модель перевантажена] чекаю 30 с…")
                time.sleep(30)
                continue
            if e.code != 429:
                raise
            text = str(e)
            if "PerDay" in text:
                raise SystemExit(
                    f"Вичерпано добовий ліміт моделі {MODEL}. Спробуйте пізніше "
                    "або задайте іншу модель у GEMINI_MODEL."
                ) from None
            m = re.search(r"'retryDelay': '(\d+)s'", text)
            delay = int(m.group(1)) + 1 if m else 60
            if delay > 90 or attempt == retries - 1:
                raise
            print(f"[ліміт API] чекаю {delay} с…")
            time.sleep(delay)


def run_agent(question, config):
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
    trace, model_calls, tokens = [], 0, 0
    for step in range(1, MAX_STEPS + 1):
        resp = generate_with_retry(contents, config)
        model_calls += 1
        if resp.usage_metadata:
            tokens += resp.usage_metadata.total_token_count or 0
        calls = resp.function_calls
        if not calls:
            return resp.text or "", trace, model_calls, tokens
        contents.append(resp.candidates[0].content)
        parts = []
        for c in calls:
            args = dict(c.args or {})
            result = call_tool(c.name, args)
            trace.append(c.name)
            print(f"[крок {step}] {c.name}({args}) -> {result}")
            parts.append(
                types.Part.from_function_response(
                    name=c.name, response={"result": result}
                )
            )
        contents.append(types.Content(role="user", parts=parts))
    return "Перевищено ліміт кроків.", trace, model_calls, tokens


TESTS = [
    ("Які суші-бари у вас є?", {"find_restaurant"}),
    ("Покажи ресторани грузинської кухні.", {"find_restaurant"}),
    (
        "Скільки їхатиме доставка на 6 км, якщо готують 20 хвилин?",
        {"calc_delivery_time"},
    ),
    ("Скільки коштують хінкалі в «Тбілісо»?", {"find_restaurant", "get_dish_price"}),
    (
        "Яка ціна піци Маргарита в піцерії «Везувій»?",
        {"find_restaurant", "get_dish_price"},
    ),
    (
        "Скільки коштує борщ з пампушками в «Смачній хаті»?",
        {"find_restaurant", "get_dish_price"},
    ),
    (
        "За скільки хвилин привезуть їжу з «Гриль Хаус»?",
        {"find_restaurant", "calc_delivery_time"},
    ),
    ("Привіт!", set()),
    ("Чим корисна гречка?", set()),
]


def evaluate(decls):
    config = make_config(decls)
    ok = total = calls_sum = tokens_sum = 0
    for query, expected in TESTS:
        for _ in range(RUNS):
            answer, trace, model_calls, tokens = run_agent(query, config)
            passed = set(trace) == expected
            ok += passed
            total += 1
            calls_sum += model_calls
            tokens_sum += tokens
            print(
                f"\n{'✓' if passed else '✗'} {query} | trace={trace} | "
                f"expected={sorted(expected)} | {answer[:200]!r}"
            )
    return (ok, total), calls_sum / total, tokens_sum / total


if __name__ == "__main__":
    if "--manual" in sys.argv:
        detailed = make_config(DECLARATIONS)
        for q in [
            "Замов, будь ласка, одну порцію хінкалі в ресторані «Тбілісо».",
            "Замов два чізбургери в бургерній «Гриль Хаус».",
            "Замов деруни в корчмі «Смачна хата».",
        ]:
            print(f"\nЗапит: {q}")
            print(f"Відповідь: {run_agent(q, detailed)[0]}")
        sys.exit()
    rows = []
    for label, decls in [("докладні", DECLARATIONS), ("спрощені", DECLARATIONS_SHORT)]:
        print(f"\n=== Опис: {label} ===")
        rows.append((label, *evaluate(decls)))
    print("\n| Опис | Точність | Сер. викликів моделі | Сер. токенів |")
    print("|---|---|---|---|")
    for label, (ok, total), calls, tokens in rows:
        acc = f"{ok}/{total} ({ok / total:.0%})"
        print(f"| {label} | {acc} | {calls:.2f} | {tokens:.0f} |")
