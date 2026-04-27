import os
from pathlib import Path

# Базовые пути
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = DATA_DIR / "chroma_db"

# Настройки модели
MODEL_NAME = "llama3.2:3b"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ai-dev.hpclab:11434")

# Настройки векторной БД
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_COLLECTION_NAME = "diplom_rag_memory"

# Настройки поиска
TOP_K_RESULTS = 3
MAX_TOOL_CALLS = 3

# ========== НОВЫЕ ПАРАМЕТРЫ ДЛЯ ОГРАНИЧЕНИЯ КОНТЕКСТА ==========
# Максимальный размер контекстного окна в токенах
MAX_CONTEXT_TOKENS = 25000  # Меняйте это значение для тестов

# Максимальное количество сообщений в истории диалога
MAX_HISTORY_MESSAGES = 10

# Максимальный размер одного документа из БД в символах
MAX_DOCUMENT_CHARS = 2000

# Создаём необходимые директории
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
(DATA_DIR / "test_documents").mkdir(parents=True, exist_ok=True)
(DATA_DIR / "knowledge_base").mkdir(parents=True, exist_ok=True)