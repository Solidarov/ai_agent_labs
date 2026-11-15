"""Evaluation test set for lab 2 ("Основи здорового харчування").

Each item in TESTS is a dict:
    id       -- "q01" ... "q20"
    question -- question in Ukrainian
    phrase   -- key phrase: a short word/phrase that MUST be contained in the
                chunk that answers the question (copied verbatim from the
                source file, including special dashes such as "–" / "—")
    source   -- file name of the document that contains the answer
    type     -- "paraphrase": question in own words, avoids the wording of the
                            answer passage (vector search should be strong);
                "exact":    question contains an exact name / number / term
                            from the passage (BM25 should be strong)

Hit criterion: a search is a hit if contains_phrase(chunk_text, phrase) is
True for at least one of the top-k retrieved chunks. Recall@k is the share of
questions with a hit; MRR uses the rank of the first chunk containing the phrase.

BASE_TESTS (first 10) is the Sufficient-level set: mixed types, every file
covered at least once. The full TESTS list is the extended set.

IN_CORPUS_QUESTIONS / OFF_TOPIC_QUESTIONS / NEAR_TOPIC_QUESTIONS are used for
calibrating the refusal threshold (NEAR_TOPIC: on nutrition, but the corpus
does not contain the answer).
"""

import re

TESTS = [
    # ---------- BASE_TESTS ----------
    {
        "id": "q01",
        "type": "paraphrase",
        "source": "01_proteins.txt",
        "question": "Скільки часу займає засвоєння продуктів перетравлення "
        "білка в кишечнику?",
        "phrase": "чотирьох годин",
    },
    {
        "id": "q02",
        "type": "exact",
        "source": "02_fats.txt",
        "question": "Хто вперше здійснив гідрогенізацію жирів у 1906 році?",
        "phrase": "Фокін",
    },
    {
        "id": "q03",
        "type": "exact",
        "source": "03_carbohydrates.txt",
        "question": "Хто у 1855 році виділив глікоген і ввів цей термін?",
        "phrase": "Клод Бернар",
    },
    {
        "id": "q04",
        "type": "paraphrase",
        "source": "04_vitamins.txt",
        "question": "Яка недуга косила мореплавців у тривалих плаваннях "
        "через брак свіжої городини та фруктів?",
        "phrase": "цингу",
    },
    {
        "id": "q05",
        "type": "exact",
        "source": "05_fiber.txt",
        "question": "Яка фізіологічна добова потреба дорослої людини "
        "в харчових волокнах?",
        "phrase": "25 до 38 г",
    },
    {
        "id": "q06",
        "type": "paraphrase",
        "source": "06_balanced_diet.txt",
        "question": "Скільки чистої води слід випивати щодня відносно маси тіла?",
        "phrase": "3–4 %",
    },
    {
        "id": "q07",
        "type": "exact",
        "source": "07_mediterranean_diet.txt",
        "question": "Хто у 50-х роках XX століття ввів у вжиток термін "
        "«середземноморська дієта»?",
        "phrase": "Маргарет Кей",
    },
    {
        "id": "q08",
        "type": "exact",
        "source": "01_proteins.txt",
        "question": "Яка частка амінокислот всмоктується через мембранний "
        "транспортер Pept1?",
        "phrase": "65—80 %",
    },
    {
        "id": "q09",
        "type": "paraphrase",
        "source": "03_carbohydrates.txt",
        "question": "Скільки атомів вуглецю зазвичай має молекула простого цукру?",
        "phrase": "від 3 до 9",
    },
    {
        "id": "q10",
        "type": "paraphrase",
        "source": "07_mediterranean_diet.txt",
        "question": "Скільки держав розташовано на берегах Середземного моря?",
        "phrase": "16 країн",
    },
    # ---------- extended set ----------
    {
        "id": "q11",
        "type": "paraphrase",
        "source": "02_fats.txt",
        "question": "Як називають штучно затверділу олію, яка йде на "
        "виробництво маргарину?",
        "phrase": "саломас",
    },
    {
        "id": "q12",
        "type": "exact",
        "source": "04_vitamins.txt",
        "question": "Хто у 1911 році виділив тіамін і показав його "
        "ефективність у лікуванні бері-бері?",
        "phrase": "Казимир Функ",
    },
    {
        "id": "q13",
        "type": "paraphrase",
        "source": "05_fiber.txt",
        "question": "Скільки рослинних волокон за день зазвичай з'їдає "
        "переважна частина людей на планеті?",
        "phrase": "не більше 25 г",
    },
    {
        "id": "q14",
        "type": "exact",
        "source": "06_balanced_diet.txt",
        "question": "Чому дорівнює коефіцієнт зношування Рубнера?",
        "phrase": "25–28 грам",
    },
    {
        "id": "q15",
        "type": "exact",
        "source": "07_mediterranean_diet.txt",
        "question": "Наскільки зменшилась смертність від серцевих нападів "
        "у дослідженні Lyon Diet Heart Study?",
        "phrase": "на 70 %",
    },
    {
        "id": "q16",
        "type": "paraphrase",
        "source": "06_balanced_diet.txt",
        "question": "Яка найменша добова кількість білка підтримує баланс "
        "між його руйнуванням і утворенням в організмі?",
        "phrase": "35 грам",
    },
    {
        "id": "q17",
        "type": "paraphrase",
        "source": "04_vitamins.txt",
        "question": "Скільки вітамінів щонайменше конче потрібні людському "
        "організму?",
        "phrase": "13 різних",
    },
    {
        "id": "q18",
        "type": "exact",
        "source": "02_fats.txt",
        "question": "До якої температури насичені жирні кислоти не втрачають "
        "карбоксильну групу і не розкладаються?",
        "phrase": "400 °C",
    },
    {
        "id": "q19",
        "type": "exact",
        "source": "05_fiber.txt",
        "question": "Який вміст харчових волокон у висівках?",
        "phrase": "45 — 55 %",
    },
    {
        "id": "q20",
        "type": "paraphrase",
        "source": "01_proteins.txt",
        "question": "Скільки енергії дає організму один грам білка?",
        "phrase": "4 ккал",
    },
]

BASE_TESTS = TESTS[:10]

# Questions answerable from the corpus (reused from TESTS).
IN_CORPUS_QUESTIONS = [
    TESTS[0]["question"],  # q01, чотирьох годин
    TESTS[5]["question"],  # q06, 3–4 %
    TESTS[9]["question"],  # q10, 16 країн
    TESTS[11]["question"],  # q12, Казимир Функ
    TESTS[15]["question"],  # q16, 35 грам
]

# Clearly unrelated to nutrition.
OFF_TOPIC_QUESTIONS = [
    "Яка відстань від Землі до Марса?",
    "Як оголосити змінну в мові програмування Python?",
    "Хто виграв чемпіонат світу з футболу 2018 року?",
    "Коли було засновано місто Рим?",
    "Як замінити гальмівні колодки в автомобілі?",
]

# On-topic (nutrition), but the corpus does not answer them
# (verified: no "кетоген", "кофеїн", "глікеміч", "інтервальн" in docs/).
NEAR_TOPIC_QUESTIONS = [
    "Що таке кетогенна дієта і як вона впливає на схуднення?",
    "Скільки кофеїну на день безпечно вживати дорослій людині?",
    "Який глікемічний індекс має білий рис?",
]

_WS = re.compile(r"\s+")


def _norm(s):
    return _WS.sub(" ", s.lower()).strip()


def contains_phrase(text, phrase):
    """Case-insensitive, whitespace-normalized substring match."""
    return _norm(phrase) in _norm(text)
