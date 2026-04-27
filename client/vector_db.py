import chromadb
from sentence_transformers import SentenceTransformer
import logging
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "client"))

from config import (
    VECTOR_DB_DIR, EMBEDDING_MODEL, CHROMA_COLLECTION_NAME, TOP_K_RESULTS
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VectorStore:
    
    def __init__(self):
        logger.info("Initializing vector database...")
        self.client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
        self.collection = self.client.get_or_create_collection(CHROMA_COLLECTION_NAME)
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Vector database ready")
    
    def add_documents(self, documents, metadata_list=None):
        try:
            if metadata_list is None:
                metadata_list = [{}] * len(documents)
            
            embeddings = self.embedder.encode(documents).tolist()
            
            self.collection.add(
                embeddings=embeddings,
                documents=documents,
                metadatas=metadata_list,
                ids=[f"doc_{i}" for i in range(len(documents))]
            )
            logger.info(f"Added {len(documents)} documents")
            return True
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            return False
    
    def search_similar(self, query, top_k=TOP_K_RESULTS):
        try:
            top_k = int(top_k)
            
            query_embedding = self.embedder.encode([query]).tolist()
            
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=top_k
            )
            
            documents = results["documents"][0] if results["documents"] else []
            logger.info(f"Found {len(documents)} relevant documents")
            return documents
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
    
    def get_collection_info(self):
        try:
            count = self.collection.count()
            return {"document_count": count}
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {"document_count": 0}