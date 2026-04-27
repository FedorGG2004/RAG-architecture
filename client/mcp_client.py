import asyncio
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
import mcp.client.stdio as stdio_client

logger = logging.getLogger(__name__)


class MCPClient:
    
    def __init__(self, server_script_path: str = None):
        self.server_script_path = server_script_path or str(
            Path(__file__).parent.parent / "mcp_servers" / "chroma_server.py"
        )
        self.session: Optional[ClientSession] = None
        self._read_stream = None
        self._write_stream = None
        self._connected = False
        self._client_context = None
    
    async def connect(self, max_retries: int = 10, retry_delay: float = 2.0) -> bool:
        """Подключается к MCP-серверу с повторными попытками"""
        for attempt in range(max_retries):
            try:
                logger.info(f"Connecting to MCP server (attempt {attempt + 1}/{max_retries}): {self.server_script_path}")
                
                server_params = StdioServerParameters(
                    command="python",
                    args=[self.server_script_path]
                )
                
                self._client_context = stdio_client.stdio_client(server_params)
                self._read_stream, self._write_stream = await self._client_context.__aenter__()
                
                self.session = ClientSession(self._read_stream, self._write_stream)
                await self.session.__aenter__()
                await self.session.initialize()
                
                self._connected = True
                logger.info("MCP client connected successfully")
                return True
                
            except Exception as e:
                logger.warning(f"Connection attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"Failed to connect after {max_retries} attempts")
                    self._connected = False
                    return False
    
    async def list_tools(self) -> List[Dict[str, Any]]:
        if not self._connected:
            raise RuntimeError("Not connected to MCP server")
        
        result = await self.session.list_tools()
        return [tool.model_dump() for tool in result.tools]
    
    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        if not self._connected:
            raise RuntimeError("Not connected to MCP server")
        
        logger.info(f"Calling tool: {name}, arguments: {arguments}")
        
        result = await self.session.call_tool(name, arguments)
        
        if result.content and len(result.content) > 0:
            return result.content[0].text
        return ""
    
    async def close(self):
        try:
            if self.session:
                await self.session.__aexit__(None, None, None)
            if self._client_context:
                await self._client_context.__aexit__(None, None, None)
            self._connected = False
            logger.info("MCP client disconnected")
        except Exception as e:
            logger.error(f"Error closing MCP client: {e}")