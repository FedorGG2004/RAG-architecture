"""
Основной класс RAG системы с поддержкой MCP и ограничением контекста
"""

import asyncio
import logging
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from openai import AsyncOpenAI

from config import (
    MODEL_NAME, OLLAMA_HOST, MAX_TOOL_CALLS,
    MAX_CONTEXT_TOKENS, MAX_HISTORY_MESSAGES
)
from client.mcp_client import MCPClient
from client.vector_db import VectorStore
from client.tokenizer_utils import tokenizer_utils

logger = logging.getLogger(__name__)


class RAGSystem:
    """
    RAG система с долгосрочной памятью и ограничением контекстного окна
    """
    
    def __init__(self, model_name: str = MODEL_NAME, use_mcp: bool = True):
        self.model_name = model_name
        self.use_mcp = use_mcp
        self.dialog_history: List[Dict[str, str]] = []
        self.vector_db = None
        
        # Инициализация клиента Ollama
        self.ollama_client = AsyncOpenAI(
            base_url=f"{OLLAMA_HOST}/v1",
            api_key="ollama"
        )
        
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "description": "Search the knowledge base for relevant information.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "The search query"},
                            "top_k": {"type": "integer", "description": "Number of results", "default": 3}
                        },
                        "required": ["query"]
                    }
                }
            }
        ]
        
        self.mcp_client: Optional[MCPClient] = None
        self._mcp_connected = False
        
        if self.use_mcp:
            self.mcp_client = MCPClient()
            logger.info("RAG system initialized with MCP client")
        else:
            self.vector_db = VectorStore()
            logger.info("RAG system initialized with direct database access")
    
    async def _ensure_mcp_connected(self) -> bool:
        if not self.use_mcp:
            return False
        if not self._mcp_connected and self.mcp_client:
            self._mcp_connected = await self.mcp_client.connect()
        return self._mcp_connected
    
    async def _search_via_mcp(self, query: str, top_k: int = 3) -> str:
        from config import MAX_DOCUMENT_CHARS
        from client.tokenizer_utils import tokenizer_utils
        
        if await self._ensure_mcp_connected():
            try:
                result = await self.mcp_client.call_tool(
                    "search_knowledge_base",
                    {"query": query, "top_k": top_k}
                )
                # Обрезаем каждый документ по символам
                documents = result.split("\n---\n")
                truncated_docs = [
                    tokenizer_utils.truncate_by_characters(doc, MAX_DOCUMENT_CHARS)
                    for doc in documents
                ]
                return "\n---\n".join(truncated_docs)
            except Exception as e:
                logger.error(f"MCP search failed: {e}")
                if self.vector_db:
                    return await self._search_direct(query, top_k)
        elif self.vector_db:
            return await self._search_direct(query, top_k)
        return "No information found in knowledge base."
    
    async def _search_direct(self, query: str, top_k: int = 3) -> str:
        from config import MAX_DOCUMENT_CHARS
        from client.tokenizer_utils import tokenizer_utils
        
        documents = self.vector_db.search_similar(query, top_k=top_k)
        if documents:
            truncated_docs = [
                tokenizer_utils.truncate_by_characters(doc, MAX_DOCUMENT_CHARS)
                for doc in documents
            ]
            return "\n---\n".join(truncated_docs)
        return "No relevant information found in the knowledge base."
    
    def _truncate_messages(self, messages: List[Dict]) -> List[Dict]:
        """Обрезает историю сообщений до MAX_CONTEXT_TOKENS"""
        from config import MAX_CONTEXT_TOKENS
        
        result = []
        current_tokens = 0
        
        # Системный промпт всегда добавляем первым
        for msg in messages:
            if msg["role"] == "system":
                result.append(msg)
                current_tokens += tokenizer_utils.count_tokens(msg["content"])
                break
        
        # Добавляем остальные сообщения с конца (самые свежие важнее)
        other_messages = [m for m in messages if m["role"] != "system"]
        for msg in reversed(other_messages):
            msg_tokens = tokenizer_utils.count_tokens(msg["content"])
            if current_tokens + msg_tokens <= MAX_CONTEXT_TOKENS:
                result.insert(1, msg)
                current_tokens += msg_tokens
            else:
                break
        
        logger.info(f"Context size: {current_tokens}/{MAX_CONTEXT_TOKENS} tokens")
        return result
    
    async def _call_model_with_tools(self, messages: List[Dict]) -> Dict[str, Any]:
        # Обрезаем сообщения до лимита
        truncated_messages = self._truncate_messages(messages)
        
        response = await self.ollama_client.chat.completions.create(
            model=self.model_name,
            messages=truncated_messages,
            tools=self.tools,
            tool_choice="auto"
        )
        
        message = response.choices[0].message
        return {
            "content": message.content or "",
            "tool_calls": message.tool_calls or []
        }
    
    async def _execute_tool_calls(self, tool_calls: List) -> List[Dict]:
        results = []
        for tool_call in tool_calls:
            if tool_call.function.name == "search_knowledge_base":
                args = json.loads(tool_call.function.arguments)
                query = args.get("query", "")
                top_k = args.get("top_k", 3)
                result = await self._search_via_mcp(query, top_k)
                results.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })
        return results
    
    async def process_query(self, user_query: str) -> str:
        from config import MAX_HISTORY_MESSAGES
        
        logger.info(f"Processing query: {user_query}")
        
        system_prompt = (
            "You are a helpful assistant with access to the knowledge base. "
            "Use search_knowledge_base when you need factual information."
        )
        
        # Формируем сообщения с ограничением истории
        messages = [{"role": "system", "content": system_prompt}]
        
        # Добавляем последние MAX_HISTORY_MESSAGES диалогов
        for entry in self.dialog_history[-MAX_HISTORY_MESSAGES:]:
            messages.append({"role": "user", "content": entry["user"]})
            messages.append({"role": "assistant", "content": entry["assistant"]})
        
        messages.append({"role": "user", "content": user_query})
        
        tool_calls_remaining = MAX_TOOL_CALLS
        
        while tool_calls_remaining > 0:
            response = await self._call_model_with_tools(messages)
            
            if response["tool_calls"]:
                messages.append({
                    "role": "assistant",
                    "content": response["content"],
                    "tool_calls": [tc.model_dump() for tc in response["tool_calls"]]
                })
                tool_results = await self._execute_tool_calls(response["tool_calls"])
                messages.extend(tool_results)
                tool_calls_remaining -= 1
                continue
            
            final_answer = response["content"].strip()
            if not final_answer:
                final_answer = "I cannot answer that question at this time."
            
            # Сохраняем в историю
            self.dialog_history.append({
                "user": user_query,
                "assistant": final_answer,
                "timestamp": datetime.now().isoformat()
            })
            
            # Ограничиваем историю по количеству сообщений
            if len(self.dialog_history) > MAX_HISTORY_MESSAGES:
                self.dialog_history = self.dialog_history[-MAX_HISTORY_MESSAGES:]
            
            if self._should_save_to_memory(user_query, final_answer):
                await self._save_to_memory(user_query, final_answer)
            
            return final_answer
        
        return "I couldn't find enough information to answer your question."
    
    def _should_save_to_memory(self, query: str, response: str) -> bool:
        if not response or len(response) < 10:
            return False
        forbidden = ["не знаю", "not found", "no information", "не нашел", "cannot answer"]
        if any(p in response.lower() for p in forbidden):
            return False
        if any(w in query.lower() for w in ["привет", "hello", "hi"]):
            return False
        return True
    
    async def _save_to_memory(self, query: str, response: str):
        try:
            if not self.vector_db:
                from vector_db import VectorStore
                self.vector_db = VectorStore()
            self.vector_db.add_documents(
                [f"Question: {query}", f"Answer: {response}"],
                [{"type": "dialog", "source": "user"}, {"type": "dialog", "source": "assistant"}]
            )
            logger.info("Dialog saved to long-term memory")
        except Exception as e:
            logger.error(f"Failed to save to memory: {e}")
    
    async def add_initial_knowledge(self):
        initial_knowledge = [
            "Machine learning is a branch of artificial intelligence that enables computers to learn from data.",
            "Python is a popular programming language for data analysis and machine learning.",
            "RAG (Retrieval-Augmented Generation) is an architecture that combines information retrieval and text generation.",
            "Ollama is a platform for running large language models locally on a computer.",
            "Vector databases store information as numerical vectors for semantic search."
        ]
        for knowledge in initial_knowledge:
            if not self.vector_db:
                from vector_db import VectorStore
                self.vector_db = VectorStore()
            self.vector_db.add_documents(
                [knowledge],
                [{"source": "base_knowledge", "type": "fact"}]
            )
        logger.info("Initial knowledge base loaded")
    
    async def get_system_info(self) -> dict:
        from config import MAX_CONTEXT_TOKENS, MAX_HISTORY_MESSAGES, MAX_DOCUMENT_CHARS
        
        info = {
            "model": self.model_name,
            "using_mcp": self.use_mcp,
            "dialog_history_length": len(self.dialog_history),
            "max_tool_calls": MAX_TOOL_CALLS,
            "max_context_tokens": MAX_CONTEXT_TOKENS,
            "max_history_messages": MAX_HISTORY_MESSAGES,
            "max_document_chars": MAX_DOCUMENT_CHARS
        }
        if self.vector_db:
            db_info = self.vector_db.get_collection_info()
            info["documents_in_db"] = db_info.get("document_count", 0)
        else:
            info["documents_in_db"] = 0
        if self.use_mcp:
            info["mcp_connected"] = self._mcp_connected
        return info
    
    async def close(self):
        if self.mcp_client:
            await self.mcp_client.close()