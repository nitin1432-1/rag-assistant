import chromadb
from llama_index.core import Settings, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai import OpenAI
# We now use OpenAI for embeddings (No local download needed)
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import logging

from app.config import settings

logger = logging.getLogger("rag_core")

class RAGService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RAGService, cls).__new__(cls)
            cls._instance.initialize()
        return cls._instance

    def initialize(self):
        logger.info("Initializing RAG Service (OpenAI Cloud Mode)...")
        
        # 1. Setup Embedding Model (OpenAI)
        # This is the key change. No more HuggingFace download.
        self.embed_model = OpenAIEmbedding(
            model="text-embedding-3-small",
            api_key=settings.OPENAI_API_KEY
        )

        # 2. Setup LLM (OpenAI GPT-4o)
        self.llm = OpenAI(
            model=settings.LLM_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.1
        )

        # 3. Configure Global Settings
        Settings.llm = self.llm
        Settings.embed_model = self.embed_model
        Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

        # 4. Initialize ChromaDB Client
        self.chroma_client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)
        logger.info(f"ChromaDB initialized at {settings.CHROMA_DB_PATH}")

    def get_vector_store(self, collection_name: str) -> ChromaVectorStore:
        chroma_collection = self.chroma_client.get_or_create_collection(collection_name)
        return ChromaVectorStore(chroma_collection=chroma_collection)

    def get_storage_context(self, vector_store: ChromaVectorStore) -> StorageContext:
        return StorageContext.from_defaults(vector_store=vector_store)

rag_service = RAGService()