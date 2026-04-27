import asyncio
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

sys.path.insert(0, str(ROOT_DIR / "client"))

from mcp.server import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import mcp.server.stdio
import mcp.types as types

from vector_db import VectorStore
from config import TOP_K_RESULTS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

vector_store = VectorStore()

server = Server("chroma-mcp-server")


@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="search_knowledge_base",
            description="Search the knowledge base for relevant information. "
                        "Use this tool when you need factual information from the company's "
                        "knowledge base to answer the user's question.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant information",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 3)",
                        "default": TOP_K_RESULTS,
                    },
                },
                "required": ["query"],
            },
        )
    ]


@server.call_tool()
async def handle_call_tool(
    name: str, arguments: dict | None
) -> list[types.TextContent]:
    if name != "search_knowledge_base":
        raise ValueError(f"Unknown tool: {name}")
    
    if not arguments:
        raise ValueError("Missing arguments")
    
    query = arguments.get("query")
    if not query:
        raise ValueError("Missing 'query' argument")
    
    top_k = arguments.get("top_k", TOP_K_RESULTS)
    
    logger.info(f"Searching knowledge base: query='{query}', top_k={top_k}")
    
    documents = vector_store.search_similar(query, top_k=top_k)
    
    if documents:
        context = "\n---\n".join(documents)
        logger.info(f"Found {len(documents)} documents")
    else:
        context = "No relevant information found in the knowledge base."
        logger.info("No documents found")
    
    return [types.TextContent(type="text", text=context)]


async def main():
    logger.info("Starting ChromaDB MCP Server...")
    
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="chroma-mcp-server",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


if __name__ == "__main__":
    asyncio.run(main())