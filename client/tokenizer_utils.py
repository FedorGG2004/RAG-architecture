"""
Утилиты для работы с токенами и ограничением контекста
"""

import logging
import tiktoken

logger = logging.getLogger(__name__)


class TokenizerUtils:
    """Класс для подсчёта токенов и обрезки текста"""
    
    def __init__(self):
        try:
            # Используем cl100k_base (для GPT-4/LLaMA)
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
            logger.info("Tokenizer initialized: cl100k_base")
        except Exception as e:
            logger.warning(f"Failed to load cl100k_base: {e}, using fallback")
            self.tokenizer = None
    
    def count_tokens(self, text: str) -> int:
        """Подсчитывает количество токенов в тексте"""
        if not text:
            return 0
        
        if self.tokenizer:
            try:
                return len(self.tokenizer.encode(text))
            except Exception as e:
                logger.warning(f"Token counting failed: {e}")
        
        # Fallback: грубая оценка (1 токен ≈ 0.75 слова)
        return len(text.split()) * 4 // 3
    
    def truncate_by_tokens(self, text: str, max_tokens: int, add_ellipsis: bool = True) -> str:
        """Обрезает текст до указанного количества токенов"""
        if self.count_tokens(text) <= max_tokens:
            return text
        
        # Обрезаем по предложениям
        sentences = text.replace('!', '.').replace('?', '.').split('. ')
        result = []
        current_tokens = 0
        ellipsis = "..." if add_ellipsis else ""
        
        for sentence in sentences:
            sentence_with_dot = sentence + ". "
            sentence_tokens = self.count_tokens(sentence_with_dot)
            
            if current_tokens + sentence_tokens <= max_tokens:
                result.append(sentence)
                current_tokens += sentence_tokens
            else:
                # Добавляем часть последнего предложения, если нужно
                remaining_tokens = max_tokens - current_tokens
                if remaining_tokens > 20:
                    words = sentence.split()
                    partial = []
                    partial_tokens = 0
                    for word in words:
                        word_tokens = self.count_tokens(word + " ")
                        if partial_tokens + word_tokens <= remaining_tokens:
                            partial.append(word)
                            partial_tokens += word_tokens
                        else:
                            break
                    if partial:
                        result.append(" ".join(partial))
                break
        
        truncated = ". ".join(result)
        if truncated and add_ellipsis and self.count_tokens(text) > max_tokens:
            truncated += "..."
        
        logger.debug(f"Truncated text from {self.count_tokens(text)} to {self.count_tokens(truncated)} tokens")
        return truncated
    
    def truncate_by_characters(self, text: str, max_chars: int) -> str:
        """Обрезает текст до указанного количества символов"""
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "..."


tokenizer_utils = TokenizerUtils()