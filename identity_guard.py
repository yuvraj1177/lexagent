"""
Contract Identity Guard
Validates contract identity before allowing full comparisons.
Legal-grade correctness: never compare unless identity is verified.
"""

from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import Counter

# Confidence thresholds
IDENTITY_CONFIDENCE_THRESHOLD = 2  # Minimum distinct metadata matches required
PARTIAL_COMPARISON_MODE = "partial"
FULL_COMPARISON_MODE = "full"
BLOCKED_MODE = "blocked"


@dataclass
class IdentityValidationResult:
    """Result of contract identity validation."""
    mode: str  # "full", "partial", or "blocked"
    confidence_score: int
    distinct_contracts: List[str]
    warning_message: Optional[str]
    document_labels: Dict[str, str]  # Maps original title to "Document A", "Document B", etc.


def extract_titles_from_nodes(source_nodes) -> List[str]:
    """Extract contract titles from retrieved nodes."""
    titles = []
    for node in source_nodes:
        title = node.metadata.get("title", None)
        if title and title != "Unknown Contract":
            titles.append(title)
    return titles


def compute_identity_confidence(titles: List[str]) -> Tuple[int, List[str]]:
    """
    Compute confidence score based on distinct contract titles.
    Returns (confidence_score, list_of_distinct_titles).
    
    Confidence is based on:
    - Number of distinct titles
    - Whether titles appear multiple times (consistency)
    """
    if not titles:
        return 0, []
    
    title_counts = Counter(titles)
    distinct_titles = list(title_counts.keys())
    
    # Confidence: count of titles that appear 2+ times (strong signal)
    strong_matches = sum(1 for count in title_counts.values() if count >= 2)
    
    # Also give partial credit for distinct titles
    confidence = strong_matches + (len(distinct_titles) // 2)
    
    return confidence, distinct_titles


def validate_contract_identity(source_nodes, query: str) -> IdentityValidationResult:
    """
    Validates whether retrieved documents can be confidently identified.
    
    Returns:
        IdentityValidationResult with mode, confidence, and document labels.
    """
    titles = extract_titles_from_nodes(source_nodes)
    confidence, distinct_titles = compute_identity_confidence(titles)
    
    # Create document labels (anonymize if needed)
    doc_labels = {}
    for i, title in enumerate(distinct_titles):
        doc_labels[title] = f"Document {chr(65 + i)}"  # A, B, C, ...
    
    # Determine mode
    if confidence >= IDENTITY_CONFIDENCE_THRESHOLD and len(distinct_titles) >= 2:
        # Full comparison allowed
        return IdentityValidationResult(
            mode=FULL_COMPARISON_MODE,
            confidence_score=confidence,
            distinct_contracts=distinct_titles,
            warning_message=None,
            document_labels=doc_labels
        )
    elif len(distinct_titles) >= 1:
        # Partial comparison - use Document A/B language
        warning = (
            "⚠️ Contract identity could not be fully verified. "
            "The following is a PARTIAL comparison using anonymized document references."
        )
        return IdentityValidationResult(
            mode=PARTIAL_COMPARISON_MODE,
            confidence_score=confidence,
            distinct_contracts=distinct_titles,
            warning_message=warning,
            document_labels=doc_labels
        )
    else:
        # Cannot proceed
        warning = (
            "I cannot reliably confirm that retrieved documents correspond to the specified companies. "
            "Please explicitly select the contracts or upload the missing agreement."
        )
        return IdentityValidationResult(
            mode=BLOCKED_MODE,
            confidence_score=0,
            distinct_contracts=[],
            warning_message=warning,
            document_labels={}
        )


def anonymize_response(response_text: str, doc_labels: Dict[str, str]) -> str:
    """
    Replace company/contract names with Document A/B labels for partial mode.
    """
    result = response_text
    for original_title, label in doc_labels.items():
        # Replace variations of the title
        result = result.replace(original_title, label)
        # Also try to replace company-like references
        # e.g., "Google's contract" -> "Document A"
        for word in original_title.split()[:2]:  # First two words usually company name
            if len(word) > 3:  # Skip short words like "Inc", "The"
                result = result.replace(f"{word}'s", f"{label}'s")
                result = result.replace(f"{word} contract", f"{label}")
    return result


def get_partial_comparison_prompt():
    """Returns the prompt for partial comparison mode."""
    from llama_index.core import PromptTemplate
    
    return PromptTemplate(
        "You are a legal contract analyst operating in PARTIAL COMPARISON MODE.\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "- Contract identity has NOT been fully verified.\n"
        "- You MUST refer to documents as 'Document A', 'Document B', etc.\n"
        "- You MUST NOT use company names (e.g., 'Google', 'Apple', 'Uber').\n"
        "- You MUST NOT make assertions like 'Company X's contract states...'\n"
        "- You MUST use section-level references: 'Section X states...', 'One document includes...'\n"
        "- You MUST label your output as a PARTIAL comparison.\n\n"
        "Context from retrieved documents:\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n\n"
        "User Query: {query_str}\n\n"
        "PARTIAL Comparison Analysis (document identities unverified):"
    )


def get_safe_qa_prompt():
    """Returns a prompt for QA mode with safer language."""
    from llama_index.core import PromptTemplate
    
    return PromptTemplate(
        "You are a legal contract analyst providing information based on retrieved documents.\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "- Base your answer ONLY on the provided context.\n"
        "- Use section-level references: 'Section X states...', 'The retrieved clause indicates...'\n"
        "- Avoid generalizing beyond the cited text.\n"
        "- If identity is unclear, say 'One retrieved document...', not 'Company X's contract...'\n\n"
        "Context:\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n\n"
        "Question: {query_str}\n\n"
        "Answer (cite specific sections):"
    )
