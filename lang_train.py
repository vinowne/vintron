import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json
from collections import Counter
from model import LangModel

# ── 0. Устройство ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Используется:", device)

# ── 1. Загружаем текст ────────────────────────────────────────
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

words = text.lower().split()
print("Слов:", len(words))

# ── 2. Словарь ───────────────────────────────────────────────
MAX_VOCAB = 10000
word_counts = Counter(words)

vocab = {w: i for i, (w, _) in enumerate(word_counts.most_common(MAX_VOCAB))}
vocab["<unk>"] = len(vocab)

unk_id = vocab["<unk>"]

# ── 3. В числа ───────────────────────────────────────────────
data = [vocab.get(w, unk_id) for w in words]

# ── 4. Dataset ───────────────────────────────────────────────
CONTEXT = 32

class TextDataset(Dataset):
    def __init__(self, data, context):
        self.data = data
        self.context = context

    def __len__(self):
        return len(self.data) - self.context - 1

    def __getitem__(self, idx):
        x = self.data[idx:idx+self.context]
        y = self.data[idx+self.context]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

dataset = TextDataset(data, CONTEXT)

# ── 5. DataLoader ────────────────────────────────────────────
BATCH_SIZE = 512

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,          # ← ВАЖНО
    num_workers=2,         # можно 2-4
    pin_memory=True        # быстрее для GPU
)

# ── 6. Модель ────────────────────────────────────────────────
model = LangModel(vocab_size=len(vocab)).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

print("Параметров:", sum(p.numel() for p in model.parameters()))

# ── 7. Обучение ──────────────────────────────────────────────
EPOCHS = 20
best_loss = float("inf")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        out = model(x_batch)
        loss = loss_fn(out[:, -1, :], y_batch)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "model.pt")
        print(f"Эпоха {epoch+1}: loss={avg_loss:.4f} ✅")
    else:
        print(f"Эпоха {epoch+1}: loss={avg_loss:.4f}")

# ── 8. Сохраняем словарь ─────────────────────────────────────
with open("vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False)

print("Лучшая loss:", best_loss)

# ── 9. Генерация ─────────────────────────────────────────────
idx_to_word = {i: w for w, i in vocab.items()}

def generate(start_words, length=30, temperature=0.8):
    model.eval()

    tokens = [vocab.get(w, unk_id) for w in start_words.lower().split()]

    while len(tokens) < CONTEXT:
        tokens = [unk_id] + tokens

    result = start_words.split()

    with torch.no_grad():
        for _ in range(length):
            x = torch.tensor([tokens[-CONTEXT:]], dtype=torch.long).to(device)
            out = model(x)

            probs = torch.softmax(out[0, -1] / temperature, dim=0)
            next_id = torch.multinomial(probs, 1).item()

            tokens.append(next_id)
            result.append(idx_to_word.get(next_id, "<unk>"))

    return " ".join(result)

print(generate("я думаю что"))