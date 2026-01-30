import pandas as pd
from llama_index.core import Document
import config

def load_cuad_data(filepath: str = config.DATA_FILE):
    """
    Loads CUAD data from parquet, deduplicates by context,
    and returns a list of LlamaIndex Documents.
    """
    print(f"Loading data from {filepath}...")
    try:
        df = pd.read_parquet(filepath)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return []

    # Basic strict checks
    if "context" not in df.columns or "title" not in df.columns:
        raise ValueError("Dataset missing required columns: 'context' or 'title'")

    # Deduplicate by context (one contract = one unique context theory)
    # CUAD has multiple rows per contract (different Q/A pairs), but context is same for the contract.
    # We want 1 Document per Contract.
    unique_contracts = df.drop_duplicates(subset=["context"])
    
    documents = []
    for _, row in unique_contracts.iterrows():
        # Create metadata
        # Some titles might be generic or NaN, handle if needed
        title = row["title"] if pd.notna(row["title"]) else "Unknown Contract"
        
        # We can add more metadata if available, e.g., source
        metadata = {
            "title": title,
            # "source": row.get("source", "CUAD Dataset")
        }
        
        doc = Document(
            text=row["context"],
            metadata=metadata,
            excluded_llm_metadata_keys=["source"], # Example
            excluded_embed_metadata_keys=["source"]
        )
        documents.append(doc)

    print(f"Loaded {len(documents)} unique contracts.")
    return documents

if __name__ == "__main__":
    docs = load_cuad_data()
    if docs:
        print(f"Sample Document Title: {docs[0].metadata['title']}")
