
import os
import json
from typing import List, Literal, Optional
from rapidfuzz import process, fuzz
from llama_index.core import (
    Settings, 
    VectorStoreIndex, 
    StorageContext, 
    load_index_from_storage,
    PromptTemplate
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.query_engine import SubQuestionQueryEngine, RouterQueryEngine
from llama_index.core.selectors import LLMSingleSelector
from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
import config

# --- GLOBALS & SETUP ---

def get_llm():
    return Ollama(model=config.LLM_MODEL, request_timeout=300.0)

def get_embed_model():
    return HuggingFaceEmbedding(model_name=config.EMBED_MODEL_NAME)

def get_reranker():
    return FlagEmbeddingReranker(
        model=config.RERANKER_MODEL_NAME,
        top_n=5
    )

def load_vector_store_index():
    """Loads the persistent ChromaDB index."""
    db = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
    chroma_collection = db.get_or_create_collection("lexagent_contracts")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store, persist_dir=config.CHROMA_DB_DIR) # Persist dir used for metadata if needed, but chroma is main
    
    # Initialize Settings globally
    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()
    
    return VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context
    )

# --- QUERY ENGINES ---

def get_vector_query_engine(index):
    """Simple Vector QA Engine with Reranking."""
    return index.as_query_engine(
        similarity_top_k=10,
        node_postprocessors=[get_reranker()]
    )

def get_comparison_query_engine(index):
    """
    Engine for comparison queries with identity validation.
    Uses partial comparison mode when identity is not verified.
    """
    from llama_index.core import PromptTemplate
    from identity_guard import get_partial_comparison_prompt
    
    # Default to partial comparison prompt (safer)
    # The router will upgrade to full comparison if identity is verified
    partial_prompt = get_partial_comparison_prompt()
    
    return index.as_query_engine(
        similarity_top_k=15,
        node_postprocessors=[get_reranker()],
        text_qa_template=partial_prompt
    )


def get_full_comparison_query_engine(index):
    """
    Engine for full comparison queries (identity verified).
    Only used when ContractIdentityGuard confirms identity.
    """
    from llama_index.core import PromptTemplate
    
    full_prompt = PromptTemplate(
        "You are a legal contract analyst. The user wants to compare aspects of different contracts.\n\n"
        "Contract identity has been VERIFIED for this comparison.\n\n"
        "Context from retrieved contracts:\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n\n"
        "User Query: {query_str}\n\n"
        "Instructions:\n"
        "1. Identify the contracts being compared.\n"
        "2. Compare the specific aspects requested.\n"
        "3. Structure your response with clear headings.\n"
        "4. Cite specific sections where possible.\n\n"
        "Comparison Analysis:"
    )
    
    return index.as_query_engine(
        similarity_top_k=15,
        node_postprocessors=[get_reranker()],
        text_qa_template=full_prompt
    )

# --- CLASSIFIER & ROUTER ---

def classify_intent(query: str) -> Literal["qa", "comparison"]:
    """
    Classifies intent using Llama 3.
    Deterministic-ish via low temp.
    """
    llm = get_llm()
    
    prompt = (
        "Classify the following query into exactly one of these categories: 'qa' or 'comparison'.\n"
        "Guidelines:\n"
        "- 'comparison': Queries asking to compare, contrast, or find differences between two or more items/contracts.\n"
        "- 'qa': Simple retrieval questions, definitions, or queries about a single concept or document.\n\n"
        f"Query: {query}\n\n"
        "Category:"
    )
    
    response = llm.complete(prompt).text.strip().lower()
    
    if "comparison" in response:
        return "comparison"
    return "qa"


class IntentRouterQueryEngine:
    """
    Custom Router with legal-grade identity validation.
    Routes to vector engine for QA, comparison engine for comparisons.
    Implements strict comparison preconditions.
    """
    def __init__(self, vector_engine, comparison_engine, index):
        self.vector_engine = vector_engine
        self.comparison_engine = comparison_engine
        self.index = index
        
    def query(self, query_str: str):
        from identity_guard import (
            validate_contract_identity, 
            anonymize_response,
            FULL_COMPARISON_MODE,
            PARTIAL_COMPARISON_MODE,
            BLOCKED_MODE
        )
        
        intent = classify_intent(query_str)
        print(f"Detected Intent: {intent}")
        
        if intent == "comparison":
            # STEP 1: Pre-retrieval to validate identity
            # Run retrieval first to get nodes for validation
            retriever = self.index.as_retriever(similarity_top_k=15)
            nodes = retriever.retrieve(query_str)
            
            # STEP 2: Validate contract identity
            validation = validate_contract_identity(nodes, query_str)
            print(f"Identity Validation: mode={validation.mode}, confidence={validation.confidence_score}")
            
            # STEP 3: Route based on validation result
            if validation.mode == BLOCKED_MODE:
                # Cannot proceed - return refusal
                from llama_index.core.base.response.schema import Response
                return Response(
                    response=validation.warning_message,
                    source_nodes=nodes,
                    metadata={
                        "identity_mode": BLOCKED_MODE,
                        "identity_warning": validation.warning_message
                    }
                )
            
            elif validation.mode == PARTIAL_COMPARISON_MODE:
                # Proceed with partial comparison (Document A/B language)
                response = self.comparison_engine.query(query_str)
                
                # Anonymize the response
                anonymized_text = anonymize_response(
                    str(response), 
                    validation.document_labels
                )
                
                # Add partial comparison header
                final_text = (
                    f"**⚠️ PARTIAL COMPARISON** - Contract identity could not be fully verified.\n\n"
                    f"{anonymized_text}"
                )
                
                from llama_index.core.base.response.schema import Response
                return Response(
                    response=final_text,
                    source_nodes=response.source_nodes,
                    metadata={
                        "identity_mode": PARTIAL_COMPARISON_MODE,
                        "identity_warning": validation.warning_message,
                        "document_labels": validation.document_labels
                    }
                )
            
            else:  # FULL_COMPARISON_MODE
                # Identity verified - proceed with full comparison
                full_engine = get_full_comparison_query_engine(self.index)
                response = full_engine.query(query_str)
                
                from llama_index.core.base.response.schema import Response
                return Response(
                    response=str(response),
                    source_nodes=response.source_nodes,
                    metadata={
                        "identity_mode": FULL_COMPARISON_MODE,
                        "verified_contracts": validation.distinct_contracts
                    }
                )
        else:
            # QA mode - use vector engine
            return self.vector_engine.query(query_str)

    async def aquery(self, query_str: str):
        # Async version delegates to sync for simplicity
        return self.query(query_str)


# --- UTILS ---

def normalize_contract_names(query: str, available_titles: List[str]) -> str:
    """
    Uses RapidFuzz to find contract names in query and replace/normalize them 
    to match metadata titles. 
    """
    if not available_titles:
        return query
        
    # Heuristic: Check for capitalized words or phrases in quotes?
    # Or just try to match the whole query against titles to find *referenced* contracts.
    
    # Requirement: "Map 'Google NDA' -> 'Google Inc NDA'"
    # We will try to extract the best match from the query words.
    
    # Let's assume the user *names* a contract in the query.
    # We'll use process.extractOne to see if the query *contains* a fuzzy match.
    # Actually, simpler: iterate titles and check partial ratio.
    # But for 2500 titles, that's okay.
    
    # Better approach:
    # 1. Identify potential entity in query (hard without NER).
    # 2. Score query against all titles using partial_ratio.
    # 3. If top match is strong, assume that's the contract.
    
    # Let's find the best matching title.
    # If the score is high enough, we can append it or use it for filtering strings?
    # The requirement says "Map ... -> correct document title".
    # We'll return the query with the normalized name appended or replaced?
    # Or return a "meta-query" object? 
    # The function signature returns string.
    
    # Let's try to extract top 3 matches
    matches = process.extract(query, available_titles, scorer=fuzz.partial_ratio, limit=3)
    
    # If a match is very strong (>85), we might assume it's relevant.
    normalized = query
    found_titles = []
    for title, score, _ in matches:
        if score > 85:
            # Check if likely a match (len difference not too huge?)
             found_titles.append(title)
             
    if found_titles:
        # Append the specific titles to the query to help the retrieval engine
        # e.g. "Compare termination in Google NDA" -> "Compare termination in Google Inc NDA (Google Inc NDA)"
        normalized += f" (Relevant Contracts: {', '.join(found_titles)})"
        
    return normalized

def get_agent_engine():
    # Load Index
    index = load_vector_store_index()
    
    # Create Engines
    vector_engine = get_vector_query_engine(index)
    comparison_engine = get_comparison_query_engine(index)
    
    # Create Custom Router with index for identity validation
    router = IntentRouterQueryEngine(vector_engine, comparison_engine, index)
    
    return router
