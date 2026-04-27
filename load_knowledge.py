import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "client"))

from client.rag_system import RAGSystem
from client.vector_db import VectorStore

async def main():
    print("=" * 60)
    print("ЗАГРУЗЧИК ЗНАНИЙ + ТЕСТОВЫЙ ЗАПРОС")
    print("=" * 60)
    
    # 1. Инициализация системы
    print("\n[1] Инициализация RAG системы...")
    rag = RAGSystem(use_mcp=True)
    
    # 2. Загрузка начальных знаний
    print("\n[2] Загрузка начальных знаний...")
    await rag.add_initial_knowledge()
    
    # 3. Загрузка большого текста в базу знаний
    print("\n[3] Загрузка большого текста в базу знаний...")
    file_path = Path("test_context_25000_tokens.txt")
    
    if not file_path.exists():
        print(f"   ОШИБКА: Файл {file_path} не найден!")
        print("   Убедитесь, что файл test_context_25000_tokens.txt в корне проекта")
        await rag.close()
        return
    
    with open(file_path, "r", encoding="utf-8") as f:
        large_text = f.read()
    
    print(f"   Файл: {file_path.name}")
    print(f"   Размер: {len(large_text)} символов")
    print(f"   Слов: {len(large_text.split())}")
    
    # Добавляем в векторную БД
    if rag.vector_db:
        rag.vector_db.add_documents(
            [large_text],
            [{"source": "test_knowledge", "type": "long_context"}]
        )
        print("   ✅ Большой текст добавлен в базу знаний")
    else:
        print("   ❌ VectorStore не инициализирован")
        await rag.close()
        return
    
    # 4. Статистика базы знаний
    print("\n[4] Статистика базы знаний...")
    info = rag.vector_db.get_collection_info()
    print(f"   Всего документов в БД: {info.get('document_count', 0)}")
    
    # 5. Тестовый запрос
    print("\n[5] Тестовый запрос...")
    test_query = "What is machine learning?"
    print(f"   Вопрос: {test_query}")
    
    start_time = time.time()
    response = await rag.process_query(test_query)
    end_time = time.time()
    
    print(f"\n[6] РЕЗУЛЬТАТ:")
    print(f"   Время ответа: {end_time - start_time:.2f} секунд")
    print(f"   Длина ответа: {len(response)} символов")
    print(f"\n   Ответ:\n{response[:500]}...")
    
    # 7. Ещё один запрос (должен быть быстрее)
    print("\n" + "=" * 60)
    print("[7] Второй запрос (кэширование)...")
    test_query2 = "What is Python?"
    print(f"   Вопрос: {test_query2}")
    
    start_time2 = time.time()
    response2 = await rag.process_query(test_query2)
    end_time2 = time.time()
    
    print(f"\n   Время ответа: {end_time2 - start_time2:.2f} секунд")
    print(f"   Ответ:\n{response2[:300]}...")
    
    # 8. Запрос по загруженному контексту
    print("\n" + "=" * 60)
    print("[8] Запрос по загруженному контексту...")
    test_query3 = "Tell me about overfitting in machine learning"
    print(f"   Вопрос: {test_query3}")
    
    start_time3 = time.time()
    response3 = await rag.process_query(test_query3)
    end_time3 = time.time()
    
    print(f"\n   Время ответа: {end_time3 - start_time3:.2f} секунд")
    print(f"   Ответ:\n{response3[:500]}...")
    
    # Закрытие
    await rag.close()
    
    print("\n" + "=" * 60)
    print("ТЕСТ ЗАВЕРШЁН")
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(main())