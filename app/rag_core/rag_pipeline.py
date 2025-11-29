import os
import shutil
import logging
import time
from tempfile import NamedTemporaryFile
from typing import AsyncGenerator

from fastapi import UploadFile, HTTPException
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document
from llama_index.core.retrievers import VectorIndexRetriever

from app.rag_core.embedding_service import rag_service
from app.rag_core.models import IngestResponse, ChatRequest

logger = logging.getLogger("rag_pipeline")

# Prompt Template as specified in requirements
SYSTEM_PROMPT_TEMPLATE = """
You are an expert technical assistant. Your answers must be concise and based *only* on the provided context. If the context does not contain the answer, state "The provided documentation does not contain sufficient information to answer this question." Do not fabricate answers.

--- CONTEXT ---
{context_str}
---

--- USER QUERY ---
{query_str}
"""

class RAGPipeline:
    
    @staticmethod
    async def ingest_document(file: UploadFile, collection_name: str) -> IngestResponse:
        """
        Processes an uploaded file: saves temp, loads, chunks, embeds, and stores in Chroma.
        """
        start_time = time.time()
        temp_path = None
        
        try:
            # 1. Save UploadFile to a temporary file on disk so SimpleDirectoryReader can read it
            suffix = os.path.splitext(file.filename)[1]
            with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                shutil.copyfileobj(file.file, temp_file)
                temp_path = temp_file.name

            logger.info(f"Processing file: {file.filename} for collection: {collection_name}")

            # 2. Load Document
            # SimpleDirectoryReader handles .pdf, .md, .txt automatically based on extension
            reader = SimpleDirectoryReader(input_files=[temp_path])
            documents = reader.load_data()

            # 3. Vector Storage Setup
            vector_store = rag_service.get_vector_store(collection_name)
            storage_context = rag_service.get_storage_context(vector_store)

            # 4. Create Index (Handles Chunking & Embedding internally via Settings)
            # The global Settings.node_parser (512/50) is used here automatically
            index = VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                show_progress=True
            )
            
            # Persist is automatic with ChromaDB PersistentClient, but we ensure the index object is built
            
            # Calculate metrics
            # Note: We query the doc store or underlying vector store to get exact chunk count if needed,
            # but for this flow, we can estimate based on the operation success.
            # A more precise way is to use the parser explicitly, but index.from_documents abstracts this.
            chunks_processed = 0 # In a real scenario, we'd inspect the node_parser output
            
            # To get exact chunks count for the response:
            nodes = rag_service.llm.metadata.model_name # Dummy access
            # We can re-parse just to count (lightweight op)
            from llama_index.core import Settings
            nodes = Settings.node_parser.get_nodes_from_documents(documents)
            chunks_processed = len(nodes)

            logger.info(f"Ingestion complete. Chunks: {chunks_processed}. Time: {time.time() - start_time:.2f}s")
            
            return IngestResponse(
                status="success",
                chunks_processed=chunks_processed,
                collection_name=collection_name
            )

        except Exception as e:
            logger.error(f"Ingestion failed: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
        finally:
            # Cleanup temp file
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    @staticmethod
    async def chat_stream(request: ChatRequest) -> AsyncGenerator[str, None]:
        """
        Retrieves context and streams LLM response.
        """
        start_time = time.time()
        
        try:
            # 1. Initialize Retrieval components
            vector_store = rag_service.get_vector_store(request.collection_name)
            
            # Validate collection exists/has data (Chroma returns count)
            if vector_store._collection.count() == 0:
                raise ValueError("Collection not found or empty")

            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
            )

            # 2. Retrieval (Top k=5)
            retriever = VectorIndexRetriever(index=index, similarity_top_k=5)
            nodes = await retriever.aretrieve(request.query)

            # 3. Zero Retrieval Handling
            if not nodes:
                logger.info("No relevant chunks found.")
                yield "The provided documentation does not contain sufficient information to answer this question."
                return

            # 4. Prompt Construction
            context_text = "\n\n".join([node.node.get_content() for node in nodes])
            
            # Injecting variables into the mandated prompt
            final_prompt = SYSTEM_PROMPT_TEMPLATE.replace("{context_str}", context_text)
            final_prompt = final_prompt.replace("{query_str}", request.query)

            logger.debug(f"Prompt constructed. Length: {len(final_prompt)}")

            # 5. Generation (Streaming)
            # We bypass the query engine abstraction to use the raw LLM stream with our strict prompt
            stream_response = await rag_service.llm.astream_complete(final_prompt)

            logger.info(f"Retrieval & Setup Latency: {(time.time() - start_time)*1000:.2f}ms")

            # 6. Yield chunks
            async for chunk in stream_response:
                yield chunk.delta

        except ValueError as ve:
             # Collection issue
             logger.warning(f"Chat Validation Error: {str(ve)}")
             raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(f"Chat Generation Error: {str(e)}")
            # If it's an OpenAI auth error/timeout, it usually bubbles up as an APIConnectionError
            # We catch generic here for the pipeline, but Main.py handles 503 mapping logic if needed
            raise e