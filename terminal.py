import sys
import random
import json
import os
import ast
import operator
import datetime
import textwrap
import wikipedia
import warnings
import re
import pathlib
from bs4 import GuessedAtParserWarning
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
import numpy as np
import speech_recognition as sr
import win32com.client

# ── стабильный вывод эмодзи ───────
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1)

warnings.filterwarnings("ignore", category=GuessedAtParserWarning)

# ── Переводчики ───────────────────────────────────────────────────────────────
def translate_en_ru(text: str) -> str:
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source="en", target="ru").translate(text)
    except Exception as e:
        print(f"[translate warn en→ru]: {e}", flush=True)
        return text

def translate_ru_en(text: str) -> str:
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source="ru", target="en").translate(text)
    except Exception as e:
        print(f"[translate warn ru→en]: {e}", flush=True)
        return text

# ── Загрузка данных ───────────────────────────────────────────────────────────
with open("datasets.json", "r", encoding="utf-8") as f:
    intents_data = json.load(f)

responses = intents_data["responses"]

texts  = []
labels = []

for intent in intents_data["intents"]:
    if isinstance(intent, list):
        intent = intent[0]
    label   = intent.get("label")
    phrases = intent.get("phrases", [])
    for phrase in phrases:
        texts.append(phrase)
        labels.append(label)

# ── Обучение модели ───────────────────────────────────────────────────────────
print("Загружаю модель sentence-transformers…")
encoder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

print("Векторизую обучающие фразы…")
X = encoder.encode(texts, show_progress_bar=False)

model = LogisticRegression(max_iter=2000, C=3.0)
model.fit(X, labels)
print("Модель готова!\n")
# ── Команды ───────────────────────────────────────────────────────────────────
commands = {
    "выход":                 "exit",
    "пока":                  "exit",
    "калькулятор":           "calculator",
    "число":                 "number",
    "камень ножницы бумага": "camen",
    "крестики нолики":       "crestiki",
    "память":                "memory",
    "доверие":               "trust",
}

# ── Эмодзи по стилю ───────────────────────────────────────────────────────────
friendly_style = ["😊","😇","🥰","😍","🤗","🙂","☺️","😌","😉","🤩","🥳","😋","🤭"]
cold_style     = ["😐","😑","😶","🫥","🙄","😒","🫤","🧐","🤨","😕","🫨","😤","😮‍💨","🥱","😪","💤","🫠","🥶"]
neutral_style  = ["😐","😑","😶","🫥","😶‍🌫️","🙂‍↕️","🤔","🧐","🤨","🫤","😮","😯","🤐"]

MAX_INPUT_LEN = 300

# ── Файлы персистентности ─────────────────────────────────────────────────────
MEMORY_FILE = "memory.json"
ERROR_FILE  = "error.json"

def load_json_list(path: str) -> list:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []

def save_json_list(path: str, data: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

MAX_MEMORY = 15
MAX_ERROR  = 15
memory = load_json_list(MEMORY_FILE)
error  = load_json_list(ERROR_FILE)

# ── Состояние ─────────────────────────────────────────────────────────────────
silent_mode    = False
silent_counter = 0
mode           = "chat"
last_label     = None
style          = "neutral"
prefix         = "🤖"
language       = "ru"
emotion = {
    "mood":    "normal",
    "fatigue": 0,
    "trust":   0,
}
repeat_counter = 0

# ── Безопасный калькулятор ────────────────────────────────────────────────────
_CALC_OPS = {
    ast.Add:  operator.add,
    ast.Sub:  operator.sub,
    ast.Mult: operator.mul,
    ast.Div:  operator.truediv,
    ast.Pow:  operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

def safe_calc(expr: str) -> float:
    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            op = _CALC_OPS.get(type(node.op))
            if op is None:
                raise ValueError("Недопустимая операция")
            left  = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError("Деление на ноль")
            return op(left, right)
        if isinstance(node, ast.UnaryOp):
            op = _CALC_OPS.get(type(node.op))
            if op is None:
                raise ValueError("Недопустимая операция")
            return op(_eval(node.operand))
        raise ValueError("Недопустимое выражение")
    tree = ast.parse(expr, mode="eval")
    return _eval(tree.body)

def try_calc_inline(text: str):
    cleaned = text.replace(",", ".").replace("х", "*").replace("×", "*").replace("÷", "/")
    if not re.fullmatch(r'[\d\s\+\-\*\/\^\(\)\.]+', cleaned):
        return None
    if not re.search(r'\d', cleaned):
        return None
    if not re.search(r'[\+\-\*\/\^]', cleaned):
        return None
    cleaned = cleaned.replace("^", "**")
    try:
        result = safe_calc(cleaned)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return str(result)
    except Exception:
        return None

# ── Вспомогательные функции ───────────────────────────────────────────────────
def get_response(key: str, fallback: str = "…") -> str:
    pool = responses.get(key)
    if pool:
        return random.choice(pool)
    return fallback

def styled_response(base_key: str) -> str:
    for key in (f"{base_key}_{style}", f"{style}_{base_key}", base_key):
        if key in responses:
            return get_response(key)
    return "…"

def update_prefix() -> None:
    global prefix
    if style == "friendly":
        prefix = random.choice(friendly_style)
    elif style == "cold":
        prefix = random.choice(cold_style)
    else:
        prefix = random.choice(neutral_style)

def update_style() -> None:
    global style
    trust = emotion["trust"]
    if trust >= 2:
        style = "friendly"
    elif trust <= -10:
        style = "cold"
    else:
        style = "neutral"

def predict(text: str):
    vec = encoder.encode([text])
    label = model.predict(vec)[0]
    confidence = max(model.predict_proba(vec)[0])
    return label, confidence

def wiki_search(query: str, respond_in_en: bool = False) -> None:
    wikipedia.set_lang("en" if respond_in_en else "ru")
    print(f"ИИ {prefix}: ищу «{query}»…")
    try:
        result = wikipedia.summary(query, sentences=3)
        output = textwrap.fill(result, width=80)
        print(f"ИИ {prefix}: {output}")
    except wikipedia.exceptions.PageError:
        msg = "I couldn't find that." if respond_in_en else "такого я не нашёл"
        print(f"ИИ {prefix}: {msg}")
    except wikipedia.exceptions.DisambiguationError as e:
        options = e.options[:5]
        first   = options[0]
        if respond_in_en:
            print(f"ИИ {prefix}: Multiple meanings, trying «{first}»…")
        else:
            print(f"ИИ {prefix}: Много значений, пробую «{first}»…")
        try:
            result = wikipedia.summary(first, sentences=3)
            output = textwrap.fill(result, width=80)
            print(f"ИИ {prefix}: {output}")
            if len(options) > 1:
                others = ", ".join(options[1:])
                if respond_in_en:
                    print(f"ИИ {prefix}: Also could mean: {others}")
                else:
                    print(f"ИИ {prefix}: Ещё варианты: {others}")
        except Exception:
            msg = "Couldn't clarify." if respond_in_en else "не смог уточнить"
            print(f"ИИ {prefix}: {msg}")
    except Exception:
        reply = styled_response("dont_know")
        if respond_in_en:
            reply = translate_ru_en(reply)
        print(f"ИИ {prefix}:", reply)
        if query not in error:
            error.append(query)
            if len(error) > MAX_ERROR:
                error.pop(0)
            save_json_list(ERROR_FILE, error)

def play_calculator() -> None:
    print(f"ИИ {prefix}: Калькулятор. Введи выражение, например: 2 + 2  (или 'выход')")
    while True:
        expr = input("Ты: ").strip()
        if expr.lower() == "выход":
            print(f"ИИ {prefix}: Выхожу из калькулятора")
            break
        try:
            result = safe_calc(expr)
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            print(f"ИИ {prefix}: = {result}")
        except ZeroDivisionError:
            print(f"ИИ {prefix}: Деление на ноль!")
        except Exception:
            print(f"ИИ {prefix}: Не могу вычислить. Используй: цифры, + - * / ** ()")

# ── Главный цикл ──────────────────────────────────────────────────────────────
while True:
    text = input("Ты: ").lower().strip()
    if not text:
        continue

    # ── Определение языка ─────────────────────────────────────────────────────
    if re.search(r'[а-яёА-ЯЁ]', text):
        language = "ru"
    else:
        language = "en"

    original_language = language

    # ── Режим тишины ──────────────────────────────────────────────────────────
    if silent_mode:
        silent_counter -= 1
        if silent_counter <= 0:
            silent_mode = False
            print(f"ИИ {prefix}: Я снова здесь")
        continue

    # ── Режим сна ─────────────────────────────────────────────────────────────
    if mode == "sleep":
        print(f"ИИ {prefix}:", get_response("sleep"))
        continue

    # ── Инлайн-калькулятор ────────────────────────────────────────────────────
    calc_result = try_calc_inline(text)
    if calc_result is not None:
        print(f"ИИ {prefix}: = {calc_result}")
        continue

    # явная команда wiki: <запрос> — обходит ML-классификатор ──────────
    if text.startswith("wiki:"):
        query = text[5:].strip()
        if query:
            wiki_search(query, respond_in_en=(original_language == "en"))
        else:
            print(f"ИИ {prefix}: Что искать? Напиши: wiki: квантовая энтропия")
        continue

    # ── Для английского текста wiki использует оригинал
    text_for_wiki = text

    # ── ML-предсказание через sentence-transformers ───────────────────────────
    label      = None
    confidence = 0.0
    try:
        label, confidence = predict(text)
    except Exception:
        label = None

    en = (original_language == "en")

    # ── Выход ─────────────────────────────────────────────────────────────────
    cmd = commands.get(text)
    if cmd == "exit" or label in ("exit", "bye"):
        if mode != "chat":
            mode = "chat"
            print(f"ИИ {prefix}:", get_response("exit"))
        else:
            print(f"ИИ {prefix}:", get_response("bye"))
            break
        continue

    # ── Просмотр памяти ───────────────────────────────────────────────────────
    if cmd == "memory" or label == "memory":
        print(f"ИИ {prefix}:", get_response("memory"))
        for i, m in enumerate(memory[-5:], 1):
            print(f"  {i}. {m}")
        continue

    # ── Показ доверия ─────────────────────────────────────────────────────────
    if cmd == "trust":
        print(f"ИИ {prefix}: уровень доверия = {emotion['trust']}")
        continue

    # ── Режим сна (по интенту) ────────────────────────────────────────────────
    if label == "sleep":
        mode = "sleep"
        print(f"ИИ {prefix}:", get_response("sleep"))
        continue

    # ── Тишина (по интенту) ───────────────────────────────────────────────────
    if label == "command_silence":
        print(f"ИИ {prefix}:", get_response("command_silence"))
        silent_mode    = True
        silent_counter = 3
        continue

    # ── Сохранение в память ───────────────────────────────────────────────────
    if original_language == "ru":
        truncated = text[:MAX_INPUT_LEN]
        if truncated not in memory:
            memory.append(truncated)
            if len(memory) > MAX_MEMORY:
                memory.pop(0)
            save_json_list(MEMORY_FILE, memory)

    # ── Усталость ─────────────────────────────────────────────────────────────
    emotion["fatigue"] += 1
    if emotion["fatigue"] >= 10:
        reply = get_response("pretend_tiredness")
        print(f"ИИ {prefix}:", translate_ru_en(reply) if en else reply)
        emotion["fatigue"] = 5
        mode = "sleep"
        continue

    # ── Доверие ───────────────────────────────────────────────────────────────
    if label in ("thanks", "praise"):
        emotion["trust"] += 1
    elif label == "insult":
        emotion["trust"] -= 1

    # ── Пересчёт стиля и префикса ─────────────────────────────────────────────
    update_style()
    update_prefix()

    # ── Повтор фраз ───────────────────────────────────────────────────────────
    if label == last_label and label is not None:
        repeat_counter += 1
    else:
        repeat_counter = 0
    last_label = label

    if repeat_counter >= 2:
        already = get_response("already_said")
        print(f"ИИ {prefix}:", translate_ru_en(already) if en else already, "…но")

    # ── Основная логика ответа ────────────────────────────────────────────────
    if confidence < 0.35 or label is None:
        wiki_search(text_for_wiki, respond_in_en=en)

    elif label == "thanks":
        reply = styled_response("thanks")
        print(f"ИИ {prefix}:", translate_ru_en(reply) if en else reply)

    elif label == "question":
        reply = styled_response("question")
        print(f"ИИ {prefix}:", translate_ru_en(reply) if en else reply)

    elif label == "praise":
        reply = styled_response("praise")
        print(f"ИИ {prefix}:", translate_ru_en(reply) if en else reply)

    elif label == "time":
        now = datetime.datetime.now()
        if en:
            print(f"ИИ {prefix}: It's {now.hour}:{now.minute:02d}")
        else:
            print(f"ИИ {prefix}: На часах {now.hour}:{now.minute:02d}")

    elif label in responses:
        reply = get_response(label)
        print(f"ИИ {prefix}:", translate_ru_en(reply) if en else reply)

    else:
        wiki_search(text_for_wiki, respond_in_en=en)