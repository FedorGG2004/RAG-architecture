import asyncio
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from client.rag_system import RAGSystem


async def main():
    print("=" * 60)
    print("DIPLOMA PROJECT: RAG Architecture for Long-Term Memory")
    print("Version with official MCP protocol")
    print("=" * 60)
    
    try:
        rag = RAGSystem()
        
        print("\nInitializing system...")
        await rag.add_initial_knowledge()
        
        print("\nSystem ready")
        print("Commands: 'quit' - exit, 'stats' - system info")
        print("-" * 60)
        
        while True:
            try:
                user_input = input("\nYour question: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\nShutting down...")
                    break
                
                if user_input.lower() == 'stats':
                    info = await rag.get_system_info()
                    print(f"\nSystem info:")
                    for key, value in info.items():
                        print(f"  {key}: {value}")
                    continue
                
                if not user_input:
                    continue
                
                print("Processing...")
                response = await rag.process_query(user_input)
                print(f"\nAnswer: {response}")
                print("-" * 60)
                
            except KeyboardInterrupt:
                print("\n\nShutting down...")
                break
            except Exception as e:
                print(f"\nError: {e}")
                
    except Exception as e:
        print(f"\nInitialization error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        await rag.close()


if __name__ == "__main__":
    asyncio.run(main())