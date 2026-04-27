import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr
from rag_system import RAGSystem

rag = None

async def get_rag():
    global rag
    if rag is None:
        rag = RAGSystem()
        await rag.add_initial_knowledge()
    return rag

async def respond(message, history):
    rag_instance = await get_rag()
    response = await rag_instance.process_query(message)
    return response

with gr.Blocks(title="RAG Assistant with Long-Term Memory") as demo:
    gr.Markdown("""
    # RAG Assistant with Long-Term Memory
    Ask any question. The system will search the knowledge base and remember valuable conversations.
    """)
    
    chatbot = gr.ChatInterface(
        fn=respond,
        title="RAG Assistant",
        description="Powered by MCP + ChromaDB + Llama 3.2",
        examples=[
            "What is machine learning?",
            "Tell me about Python",
            "What is RAG architecture?"
        ]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)