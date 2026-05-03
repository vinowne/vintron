import pathlib

# Папка где лежат все книги
books_dir = pathlib.Path("books")

# Сюда запишем всё объединённое
result = ""

for book in books_dir.glob("*.txt"):
    print(f"Читаю: {book.name}")
    with open(book, "r", encoding="utf-8", errors="ignore") as f:
        result += f.read() + "\n"

# Сохраняем в один файл
with open("data.txt", "w", encoding="utf-8") as f:
    f.write(result)

print(f"Готово! Символов всего: {len(result)}")