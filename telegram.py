import random
import json
import os
import ast
import operator
import datetime
import textwrap
import wikipedia
import warnings
import asyncio
import re
from aiogram import Bot, Dispatcher
from aiogram.types import Message
from aiogram.filters import CommandStart, Command
from bs4 import GuessedAtParserWarning
from aiogram.types import FSInputFile
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
import numpy as np
 
warnings.filterwarnings("ignore", category=GuessedAtParserWarning)
 
TOKEN = "8556912497:AAEc91I64JBj62iv-cEtkyEDjRK9knZQxr4"
 
bot = Bot(token=TOKEN)
dp  = Dispatcher()
 
# ── Переводчики ───────────────────────────────────────────────────────────────
def translate_en_ru(text: str) -> str:
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source="en", target="ru").translate(text)
    except Exception:
        return text
 
def translate_ru_en(text: str) -> str:
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source="ru", target="en").translate(text)
    except Exception:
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
# ── Эмодзи по стилю ───────────────────────────────────────────────────────────
friendly_style = ["😊","😇","🥰","😍","🤗","🙂","☺️","😌","😉","🤩","🥳","😋","🤭"]
cold_style     = ["😐","😑","😶","🫥","🙄","😒","🫤","🧐","🤨","😕","🫨","😤","😮‍💨","🥱","😪","💤","🫠","🥶"]
neutral_style  = ["😐","😑","😶","🫥","😶‍🌫️","🙂‍↕️","🤔","🧐","🤨","🫤","😮","😯","🤐"]
 
MAX_INPUT_LEN = 300
MAX_MEMORY    = 15
MAX_ERROR     = 15
 
MEMORY_FILE = "memory.json"
ERROR_FILE  = "error.json"
 
# ── Персистентность ───────────────────────────────────────────────────────────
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
 
memory    = load_json_list(MEMORY_FILE)
error_log = load_json_list(ERROR_FILE)
 
# ── Состояние пользователей ───────────────────────────────────────────────────
users = {}
 
def get_user(user_id: int) -> dict:
    if user_id not in users:
        users[user_id] = {
            "emotion":        {"fatigue": 0, "trust": 0},
            "style":          "neutral",
            "prefix":         "🤖",
            "mode":           "chat",
            "silent_mode":    False,
            "silent_counter": 0,
            "last_label":     None,
            "repeat_counter": 0,
            "number_state":   None,
            "crestiki_state": None,
        }
    return users[user_id]
 
# ── Вспомогательные функции ───────────────────────────────────────────────────
def get_resp(key: str, fallback: str = "…") -> str:
    pool = responses.get(key)
    return random.choice(pool) if pool else fallback
 
def styled_resp(u: dict, base_key: str) -> str:
    key = f"{base_key}_{u['style']}"
    return get_resp(key) if key in responses else get_resp(base_key)
 
def update_style(u: dict) -> None:
    trust = u["emotion"]["trust"]
    if trust >= 2:
        u["style"]  = "friendly"
        u["prefix"] = random.choice(friendly_style)
    elif trust <= -10:
        u["style"]  = "cold"
        u["prefix"] = random.choice(cold_style)
    else:
        u["style"]  = "neutral"
        u["prefix"] = random.choice(neutral_style)
 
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
 
# ── ML-предсказание ───────────────────────────────────────────────────────────
def predict(text: str):
    vec = encoder.encode([text])
    label = model.predict(vec)[0]
    confidence = max(model.predict_proba(vec)[0])
    return label, confidence
 
# ── Wikipedia ─────────────────────────────────────────────────────────────────
async def wiki_search(msg: Message, query: str, en: bool) -> None:
    wikipedia.set_lang("en" if en else "ru")
    if not msg.from_user:
        return
    u      = get_user(msg.from_user.id)
    prefix = u["prefix"]
    text_for_searching = "searching" if en else "ищу "
    await msg.answer(f"{prefix} {text_for_searching} «{query}»…")
    try:
        result = wikipedia.summary(query, sentences=3)
        await msg.answer(f"{prefix} {result}")
    except wikipedia.exceptions.PageError:
        text = "I couldn't find that." if en else "такого я не нашёл"
        await msg.answer(f"{prefix} {text}")
    except wikipedia.exceptions.DisambiguationError as e:
        options = e.options[:5]
        first   = options[0]
        if en:
            await msg.answer(f"{prefix} Multiple meanings, trying «{first}»…")
        else:
            await msg.answer(f"{prefix} Много значений, пробую «{first}»…")
        try:
            result = wikipedia.summary(first, sentences=3)
            await msg.answer(f"{prefix} {result}")
            if len(options) > 1:
                others = ", ".join(options[1:])
                if en:
                    await msg.answer(f"{prefix} Also could mean: {others}")
                else:
                    await msg.answer(f"{prefix} Ещё варианты: {others}")
        except Exception:
            msg_text = "Couldn't clarify." if en else "не смог уточнить"
            await msg.answer(f"{prefix} {msg_text}")
    except Exception:
        reply = styled_resp(u, "dont_know")
        if en:
            reply = translate_ru_en(reply)
        await msg.answer(f"{prefix} {reply}")
        if query not in error_log:
            error_log.append(query)
            if len(error_log) > MAX_ERROR:
                error_log.pop(0)
            save_json_list(ERROR_FILE, error_log)
 
# ── Мини-игры (пошаговые) ─────────────────────────────────────────────────────
def number_step(u: dict, text: str) -> str:
    if u["number_state"] is None:
        secret = random.randint(1, 100)
        u["number_state"] = {"secret": secret, "attempts": 0}
        return "Загадал число от 1 до 100. Угадывай!"
    state = u["number_state"]
    if not text.lstrip("-").isdigit():
        return "Введи целое число от 1 до 100"
    guess = int(text)
    if not (1 <= guess <= 100):
        return "Число должно быть от 1 до 100"
    state["attempts"] += 1
    if guess < state["secret"]:
        return "Больше ↑"
    elif guess > state["secret"]:
        return "Меньше ↓"
    else:
        attempts = state["attempts"]
        u["number_state"] = None
        u["mode"] = "chat"
        return f"Верно! Угадал за {attempts} попыток 🎉"
 
def camen_step(u: dict, text: str) -> str:
    choices = ["камень", "ножницы", "бумага"]
    beats   = {"камень": "ножницы", "ножницы": "бумага", "бумага": "камень"}
    if text not in choices:
        return "Выбери: камень, ножницы или бумага"
    bot_choice = random.choice(choices)
    if text == bot_choice:
        result = "Ничья!"
    elif beats[text] == bot_choice:
        result = "Ты победил! 🎉"
    else:
        result = "Я победил 😏"
    u["mode"] = "chat"
    return f"Я выбрал: {bot_choice}\n{result}\nНапиши 'камень ножницы бумага' чтобы сыграть снова"
 
def draw_board(board: list) -> str:
    b = board
    return (
        f" {b[0]} | {b[1]} | {b[2]}\n"
        f"---+---+---\n"
        f" {b[3]} | {b[4]} | {b[5]}\n"
        f"---+---+---\n"
        f" {b[6]} | {b[7]} | {b[8]}"
    )
 
def check_winner(board: list):
    lines = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
    for a, b, c in lines:
        if board[a] == board[b] == board[c] != " ":
            return board[a]
    return None
 
def crestiki_step(u: dict, text: str) -> str:
    if u["crestiki_state"] is None:
        board = [" "] * 9
        u["crestiki_state"] = {"board": board}
        return draw_board(board) + "\nТы ходишь X. Напиши номер клетки (1–9)"
    board = u["crestiki_state"]["board"]
    if not text.isdigit():
        return "Напиши номер от 1 до 9"
    pos_num = int(text)
    if not (1 <= pos_num <= 9):
        return "Напиши номер от 1 до 9"
    pos = pos_num - 1
    if board[pos] != " ":
        return "Клетка занята, выбери другую"
    board[pos] = "X"
    winner = check_winner(board)
    if winner or " " not in board:
        u["crestiki_state"] = None
        u["mode"] = "chat"
        result_msg = "Ничья!" if not winner else ("Ты победил! 🎉" if winner == "X" else "Я победил 😏")
        return draw_board(board) + f"\n{result_msg}\nНапиши 'крестики нолики' чтобы сыграть снова"
    free = [i for i, v in enumerate(board) if v == " "]
    bot_pos = random.choice(free)
    board[bot_pos] = "O"
    winner = check_winner(board)
    if winner or " " not in board:
        u["crestiki_state"] = None
        u["mode"] = "chat"
        result_msg = "Ничья!" if not winner else ("Ты победил! 🎉" if winner == "X" else "Я победил 😏")
        return draw_board(board) + f"\n{result_msg}\nНапиши 'крестики нолики' чтобы сыграть снова"
    return draw_board(board) + "\nТвой ход (1–9)"
 
def calc_step(u: dict, text: str) -> str:
    if text in ("выход", "стоп", "хватит"):
        u["mode"] = "chat"
        return "Выхожу из калькулятора"
    try:
        expr   = text.replace(",", ".").replace("х", "*").replace("×", "*").replace("÷", "/")
        result = safe_calc(expr)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return f"= {result}"
    except ZeroDivisionError:
        return "Деление на ноль!"
    except Exception:
        return "Не понял выражение. Пиши типа: 2 + 2 или 10 / 3. Напиши 'выход' чтобы выйти"
 
# ── Команды бота ──────────────────────────────────────────────────────────────
@dp.message(CommandStart())
async def start(msg: Message):
    await msg.answer_photo(
        FSInputFile("картинки/приветствие.png"),
        caption=(
            "Привет! Я не просто бот — я умею думать, играть и считать 🤖✨\n"
            "Пиши как удобно: по-русски или in English\n"
            "Потерялся? /help спасёт 😉"
        )
    )
 
@dp.message(Command("help"))
async def help_cmd(msg: Message):
    await msg.answer(
        "Что умею:\n"
        "• просто общаться (на русском и английском)\n"
        "• калькулятор — считаю выражения\n"
        "• число — угадай число\n"
        "• камень ножницы бумага — играем\n"
        "• крестики нолики — тоже играем\n"
        "• память — покажу что помню\n"
        "• доверие — покажу уровень доверия\n"
        "• пока — попрощаемся"
    )
 
# ── Главный обработчик ────────────────────────────────────────────────────────
@dp.message()
async def handle(msg: Message):
    global memory, error_log
 
    if not msg.from_user:
        return
    user_id = msg.from_user.id
    text    = msg.text.lower().strip() if msg.text else ""
    u       = get_user(user_id)
 
    if not text:
        return
 
    prefix = u["prefix"]
 
    # ── Определение языка ─────────────────────────────────────────────────────
    if re.search(r'[а-яёА-ЯЁ]', text):
        original_language = "ru"
    else:
        original_language = "en"
 
    en = (original_language == "en")
 
    # ── Режим тишины ──────────────────────────────────────────────────────────
    if u["silent_mode"]:
        u["silent_counter"] -= 1
        if u["silent_counter"] <= 0:
            u["silent_mode"] = False
            await msg.answer(f"{prefix} Я снова здесь")
        return
 
    # ── Режим сна ─────────────────────────────────────────────────────────────
    if u["mode"] == "sleep":
        reply = get_resp("sleep")
        await msg.answer(f"{prefix} {translate_ru_en(reply) if en else reply}")
        return
 
    # ── Режимы мини-игр ───────────────────────────────────────────────────────
    if u["mode"] == "calculator":
        answer = calc_step(u, text)
        await msg.answer(f"{prefix} {answer}")
        return
 
    if u["mode"] == "number":
        answer = number_step(u, text)
        await msg.answer(f"{prefix} {answer}")
        return
 
    if u["mode"] == "camen":
        answer = camen_step(u, text)
        await msg.answer(f"{prefix} {answer}")
        return
 
    if u["mode"] == "crestiki":
        answer = crestiki_step(u, text)
        await msg.answer(f"{prefix} {answer}")
        return
 
    # ── Инлайн-калькулятор (до ML) ────────────────────────────────────────────
    calc_result = try_calc_inline(text)
    if calc_result is not None:
        await msg.answer(f"{prefix} = {calc_result}")
        return
 
    # ── ML-предсказание через sentence-transformers ───────────────────────────
    # Модель многоязычная — передаём текст напрямую без перевода
    text_for_wiki = text
 
    label      = None
    confidence = 0.0
    try:
        label, confidence = predict(text)
    except Exception:
        label = None
 
    # ── Выход / прощание ──────────────────────────────────────────────────────
    if text in ("выход", "пока") or label in ("exit", "bye"):
        reply = get_resp("bye")
        await msg.answer(f"{prefix} {translate_ru_en(reply) if en else reply}")
        return
 
    # ── Команды ───────────────────────────────────────────────────────────────
    if text == "калькулятор" or label == "calculator":
        u["mode"] = "calculator"
        reply = get_resp("calculator_on", "Калькулятор включён. Введи выражение, например: 2 + 2. Напиши 'выход' чтобы выйти")
        await msg.answer(f"{prefix} {reply}")
        return
 
    if text == "число" or label == "number":
        u["mode"] = "number"
        u["number_state"] = None
        answer = number_step(u, text)
        await msg.answer(f"{prefix} {answer}")
        return
 
    if text == "камень ножницы бумага" or label == "camen":
        u["mode"] = "camen"
        await msg.answer(f"{prefix} Давай! Пиши: камень, ножницы или бумага")
        return
 
    if text == "крестики нолики" or label == "crestiki":
        u["mode"] = "crestiki"
        u["crestiki_state"] = None
        answer = crestiki_step(u, text)
        await msg.answer(f"{prefix} {answer}")
        return
 
    if text == "память" or label == "memory":
        last     = memory[-5:] if memory else []
        mem_text = "\n".join(f"{i+1}. {m}" for i, m in enumerate(last)) if last else "Пока ничего не помню"
        reply    = get_resp("memory", "Вот что я помню:")
        await msg.answer(f"{prefix} {reply}\n{mem_text}")
        return
 
    if text == "доверие":
        await msg.answer(f"{prefix} Уровень доверия: {u['emotion']['trust']}")
        return
 
    if label == "command_silence":
        reply = get_resp("command_silence")
        await msg.answer(f"{prefix} {translate_ru_en(reply) if en else reply}")
        u["silent_mode"]    = True
        u["silent_counter"] = 3
        return
 
    if label == "sleep":
        u["mode"] = "sleep"
        reply = get_resp("sleep")
        await msg.answer(f"{prefix} {translate_ru_en(reply) if en else reply}")
        return
 
    # ── Сохранение в память (только русский оригинал) ─────────────────────────
    if original_language == "ru":
        truncated = text[:MAX_INPUT_LEN]
        if truncated not in memory:
            memory.append(truncated)
            if len(memory) > MAX_MEMORY:
                memory.pop(0)
            save_json_list(MEMORY_FILE, memory)
 
    # ── Усталость ─────────────────────────────────────────────────────────────
    u["emotion"]["fatigue"] += 1
    if u["emotion"]["fatigue"] >= 10:
        reply = get_resp("pretend_tiredness")
        await msg.answer(f"{prefix} {translate_ru_en(reply) if en else reply}")
        u["emotion"]["fatigue"] = 5
        u["mode"] = "sleep"
        return
 
    # ── Доверие ───────────────────────────────────────────────────────────────
    if label in ("thanks", "praise"):
        u["emotion"]["trust"] += 1
    elif label == "insult":
        u["emotion"]["trust"] -= 1
 
    # ── Пересчёт стиля и префикса ─────────────────────────────────────────────
    update_style(u)
    prefix = u["prefix"]
 
    # ── Повтор фраз ───────────────────────────────────────────────────────────
    if label == u["last_label"] and label is not None:
        u["repeat_counter"] += 1
    else:
        u["repeat_counter"] = 0
    u["last_label"] = label
 
    if u["repeat_counter"] >= 2:
        already = get_resp("already_said")
        await msg.answer(f"{prefix} {translate_ru_en(already) if en else already} …но")
 
    # ── Основная логика ответа ────────────────────────────────────────────────
    if confidence < 0.35 or label is None:
        await wiki_search(msg, text_for_wiki, en)
 
    elif label == "thanks":
        reply = styled_resp(u, "thanks")
        await msg.answer(f"{prefix} {translate_ru_en(reply) if en else reply}")
 
    elif label == "question":
        reply = styled_resp(u, "question")
        await msg.answer(f"{prefix} {translate_ru_en(reply) if en else reply}")
 
    elif label == "praise":
        reply = styled_resp(u, "praise")
        await msg.answer(f"{prefix} {translate_ru_en(reply) if en else reply}")
 
    elif label == "time":
        now = datetime.datetime.now()
        if en:
            await msg.answer(f"{prefix} It's {now.hour}:{now.minute:02d}")
        else:
            await msg.answer(f"{prefix} На часах {now.hour}:{now.minute:02d}")
 
    elif label in responses:
        reply = get_resp(label)
        await msg.answer(f"{prefix} {translate_ru_en(reply) if en else reply}")
 
    else:
        await wiki_search(msg, text_for_wiki, en)
 
 
async def main():
    await dp.start_polling(bot)
 
if __name__ == "__main__":
    asyncio.run(main())