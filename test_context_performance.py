import asyncio
import time
import sys
from pathlib import Path

# Добавляем корневую папку в путь для импорта
sys.path.insert(0, str(Path(__file__).parent))
# Добавляем папку client в путь
sys.path.insert(0, str(Path(__file__).parent / "client"))

from client.rag_system import RAGSystem

async def test_large_context():
    # Выбираем файл для теста
    file_path = Path("test_context_25000_tokens.txt")
    
    if not file_path.exists():
        print(f"Файл {file_path} не найден!")
        print("Доступные файлы:")
        for f in Path(".").glob("test_context_*.txt"):
            print(f"  - {f.name}")
        return
    
    # Читаем тестовый файл
    with open(file_path, "r", encoding="utf-8") as f:
        large_text = f.read()
    
    print(f"Файл: {file_path.name}")
    print(f"Размер: {len(large_text)} символов")
    print(f"Слов: {len(large_text.split())}")
    print()
    
    # Инициализируем систему
    print("Инициализация RAG системы...")
    rag = RAGSystem(use_mcp=True)
    await rag.add_initial_knowledge()
    
    print("\nОтправка ОДНОГО запроса с большим текстом...")
    start_time = time.time()
    
    # ОДИН запрос с большим текстом
    response = await rag.process_query(large_text)
    
    end_time = time.time()
    print(f"\nВремя обработки: {end_time - start_time:.2f} секунд")
    print(f"Длина ответа: {len(response)} символов")
    print(f"\nОтвет (первые 500 символов):\n{response[:500]}...")
    
    await rag.close()

if __name__ == "__main__":
    asyncio.run(test_large_context())