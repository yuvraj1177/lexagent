
import os
import shutil
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
import config
from ingest import load_cuad_data

def build_index():
    # 1. Load Data
    documents = load_cuad_data()
    if not documents:
        print("No documents loaded. Exiting.")
        return

    print(f"Loaded {len(documents)} documents. Starting indexing pipeline...")

    # 2. Setup Embedding Model
    print(f"Initializing Embedding Model: {config.EMBED_MODEL_NAME}...")
    embed_model = HuggingFaceEmbedding(model_name=config.EMBED_MODEL_NAME)
    Settings.embed_model = embed_model
    Settings.chunk_size = config.CHUNK_SIZE
    Settings.chunk_overlap = config.CHUNK_OVERLAP

    # 3. Setup Vector Store
    print(f"Initializing ChromaDB at {config.CHROMA_DB_DIR}...")
    db = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
    chroma_collection = db.get_or_create_collection("lexagent_contracts")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 4. Create Index (Chunking -> Embedding -> Storing)
    # Using from_documents handles the splitting (via Settings or transformation arg) and ingestion
    print("Building VectorStoreIndex (this may take a while)...")
    
    # We use the transformation logic implicit in from_documents with the global Settings
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True
    )
    
    # Explicitly persist the docstore and index store
    index.storage_context.persist(persist_dir=config.CHROMA_DB_DIR)

    print("Index built and persisted successfully to ./chroma_db")

if __name__ == "__main__":
    build_index()
