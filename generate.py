import torch
import json
from model import LangModel

with open("vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

# Обратный словарь: число → слово
idx_to_word = {idx: word for word, idx in vocab.items()}

print(f"Словарь загружен: {len(vocab)} слов")

model = LangModel(vocab_size=len(vocab))
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()

print("Модель загружена!")

def generate(start_word, length=20, temperature=0.8):
    if start_word not in vocab:
        print(f"Слово '{start_word}' не в словаре!")
        return ""

    result = [start_word]
    current = torch.tensor([[vocab[start_word]]])

    with torch.no_grad():
        for _ in range(length):
            out   = model(current)
            probs = torch.softmax(out[0, -1, :] / temperature, dim=0)
            next_id = torch.multinomial(probs, 1).item()
            result.append(idx_to_word[next_id])
            current = torch.tensor([[next_id]])

    return " ".join(result)

# Запуск
print("\nГенератор готов! Введи начало фразы.")
while True:
    text = input("\nНачало: ").strip().lower()
    if text in ("пока", "выход"):
        break
    if text not in vocab:
        print(f"Слово '{text}' не в словаре. Попробуй другое.")
        continue
    print(generate(text, length=20, temperature=0.8))