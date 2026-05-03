import torch
import torch.nn as nn

class LangModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        # Шаг 1: слово → вектор из 128 чисел
        self.embed = nn.Embedding(vocab_size, 128)

        # Позиционное кодирование — говорит модели
        # где в предложении находится каждое слово
        self.pos_embed = nn.Embedding(512, 128)

        # Шаг 2: Transformer — видит все слова сразу
        # nhead=4 — смотрит с 4 сторон одновременно
        # num_layers=4 — 4 слоя глубины
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=512,  # ← обратно
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=4  # ← обратно
        )
        # Шаг 3: из памяти → вероятность каждого слова
        self.head = nn.Linear(128, vocab_size)

    def forward(self, x):
        # Добавляем позиции слов
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)

        # Слово + его позиция в предложении
        x = self.embed(x) + self.pos_embed(positions)

        # Прогоняем через Transformer
        x = self.transformer(x)

        # Получаем вероятности слов
        x = self.head(x)
        return x