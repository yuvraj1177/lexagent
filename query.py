
import time
from typing import List, Dict, Any
from agent import get_agent_engine, classify_intent
from llama_index.core import Response

# Cache the engine essentially (global variable for simplicity in this script scope)
_ENGINE = None

def init_engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = get_agent_engine()
    return _ENGINE

def process_query(user_query: str) -> Dict[str, Any]:
    """
    Process the query end-to-end with legal-grade identity validation
    and entity disambiguation.
    """
    from legal_preprocessor import LegalQueryPreprocessor, should_use_fallback_definition
    
    engine = init_engine()
    preprocessor = LegalQueryPreprocessor()
    
    start_time = time.time()
    
    # Step 1: Preprocess query for legal context
    query_context = preprocessor.process(user_query)
    processed_query = query_context["processed_query"]
    
    # Classify intent
    intent = classify_intent(user_query)
    
    # Run Query with enhanced context
    try:
        response = engine.query(processed_query)
    except Exception as e:
        return {
            "answer": f"Error fulfilling request: {str(e)}",
            "citations": [],
            "latency": time.time() - start_time,
            "intent": intent, 
            "warning": "⚠️ Error Occurred",
            "identity_mode": None
        }
    
    duration = time.time() - start_time
    
    # Extract identity metadata if present
    identity_mode = None
    identity_warning = None
    if hasattr(response, 'metadata') and response.metadata:
        identity_mode = response.metadata.get("identity_mode")
        identity_warning = response.metadata.get("identity_warning")
    
    # Post-Process / Guardrails
    answer_text = str(response)
    source_nodes = response.source_nodes if hasattr(response, 'source_nodes') and response.source_nodes else []
    
    warning = identity_warning
    
    # COMPARISON SYNTHESIS: Apply structured output for comparison queries
    if intent == "comparison" and source_nodes:
        from comparison_synthesizer import ComparisonSynthesizer, extract_entities_from_nodes
        
        synthesizer = ComparisonSynthesizer()
        comparison_result = synthesizer.synthesize(source_nodes, user_query, answer_text)
        
        if comparison_result.is_valid:
            answer_text = synthesizer.format_output(comparison_result)
        else:
            # Dual-entity validation failed
            # Intent Fallback: If exactly one entity found, downgrade to QA (show info for that entity)
            # instead of blocking entirely.
            entity_nodes = extract_entities_from_nodes(source_nodes, user_query)
            found_entities = [e for e in entity_nodes.keys() if e != "Other"]
            
            if len(found_entities) == 1:
                # Fallback to standard QA - Keep original LLM response (or generic answer)
                # But append a clear notice about the missing context
                # REGRESSION FIX: Do NOT use original LLM response (answer_text) as it may hallucinate missing entity.
                # Generate safe response from nodes only.
                safe_response = synthesizer.generate_single_entity_response(entity_nodes, user_query)
                answer_text = safe_response
                entity_name = found_entities[0]
                warning = f"⚠️ Comparison not possible (only {entity_name} found). Showing available information."
            else:
                # 0 or 2+ ambiguous entities - Block
                warning = comparison_result.validation_error
                answer_text = (
                    f"⚠️ **Comparison Incomplete**\n\n"
                    f"{comparison_result.summary}\n\n"
                    f"*Please ensure both contracts are available in the knowledge base.*"
                )
    
    # Check similarity scores for fallback logic
    # Defensive coding: handled node.score being None safely
    scores = []
    if source_nodes:
        for node in source_nodes:
            if hasattr(node, 'score') and node.score is not None:
                scores.append(node.score)
    
    # Entity Disambiguation Guard:
    # If legal acronym + company context but low similarity, use fallback definition
    if query_context and query_context.get("needs_legal_context") and should_use_fallback_definition(scores, threshold=0.5):
        # Only apply for non-comparison queries (comparison has its own synthesis)
        if intent != "comparison":
            fallback = query_context.get("fallback_response")
            if fallback:
                answer_text = fallback
                warning = "ℹ️ This is a general definition. Specific contract clauses were not found with high confidence."
    
    # Standard guardrails
    if not source_nodes:
        if query_context and query_context.get("fallback_response"):
            answer_text = query_context["fallback_response"]
            warning = "No matching documents found. Showing general definition."
        else:
            answer_text = "I do not have enough information in the documents to answer this."
            warning = "No sources found."
    elif scores and max(scores) < 0.4 and intent != "comparison":
        score_warning = "⚠️ This answer may be incomplete or unverifiable (low similarity score)."
        if warning:
            warning = f"{warning}\n{score_warning}"
        else:
            warning = score_warning

    # Format Citations
    formatted_citations = []
    for i, node in enumerate(source_nodes):
        if not node:
            continue
            
        meta = node.metadata if hasattr(node, 'metadata') and node.metadata else {}
        title = meta.get("title", "Unknown Contract")
        
        # For partial mode, anonymize titles in citations
        if identity_mode == "partial":
            doc_labels = response.metadata.get("document_labels", {}) if hasattr(response, 'metadata') and response.metadata else {}
            title = doc_labels.get(title, f"Document {chr(65 + i)}")
        
        node_text = node.text if hasattr(node, 'text') and node.text else ""
        text_snippet = node_text[:200] + "..." if len(node_text) > 200 else node_text
        
        formatted_citations.append({
            "id": i + 1,
            "title": title,
            "text": text_snippet,
            "score": node.score if hasattr(node, 'score') else None
        })

    return {
        "answer": answer_text,
        "citations": formatted_citations,
        "latency": round(duration, 3),
        "intent": intent,
        "warning": warning,
        "identity_mode": identity_mode
    }

if __name__ == "__main__":
    # Test
    # Ensure DB exists first
    print(process_query("What is the jurisdiction?"))
