
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")
DATA_FILE = os.path.join(DATA_DIR, "cuad.parquet")

# Models
LLM_MODEL = "llama3"
EMBED_MODEL_NAME = "BAAI/bge-m3"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# Indexing
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# App
STREAMLIT_PORT = 8501
