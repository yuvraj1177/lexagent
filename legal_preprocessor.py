"""
Legal Query Preprocessor
Handles entity disambiguation and context-aware query processing.
Ensures legal acronyms are correctly interpreted in context.
"""

from typing import Dict, List, Tuple, Optional
import re

# Common legal acronyms and their correct meanings
LEGAL_ACRONYMS = {
    "NDA": "Non-Disclosure Agreement",
    "NCA": "Non-Compete Agreement",
    "MSA": "Master Service Agreement",
    "SLA": "Service Level Agreement",
    "SOW": "Statement of Work",
    "IP": "Intellectual Property",
    "EULA": "End User License Agreement",
    "TOS": "Terms of Service",
    "DPA": "Data Processing Agreement",
    "LOI": "Letter of Intent",
    "MOU": "Memorandum of Understanding",
    "POA": "Power of Attorney",
}

# Common company name patterns
COMPANY_PATTERNS = [
    r'\b(Google|Apple|Microsoft|Amazon|Meta|Facebook|Netflix|Uber|Lyft|Twitter|X)\b',
    r'\b(IBM|Oracle|Salesforce|Adobe|Intel|Cisco|Dell|HP|SAP)\b',
    r'\b(\w+)\s+(Inc|Corp|LLC|Ltd|Co|Company|Corporation)\b',
]

# Regulatory/non-legal acronyms to deprioritize when company context is present
REGULATORY_ACRONYMS = {
    "ANDA": "Abbreviated New Drug Application",
    "FDA": "Food and Drug Administration",
    "EPA": "Environmental Protection Agency",
    "SEC": "Securities and Exchange Commission",
}


def extract_company_names(query: str) -> List[str]:
    """Extract company names from query."""
    companies = []
    for pattern in COMPANY_PATTERNS:
        matches = re.findall(pattern, query, re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                companies.append(match[0])
            else:
                companies.append(match)
    return list(set(companies))


def extract_legal_acronyms(query: str) -> List[Tuple[str, str]]:
    """Extract legal acronyms and their meanings from query."""
    found = []
    query_upper = query.upper()
    for acronym, meaning in LEGAL_ACRONYMS.items():
        if acronym in query_upper or acronym.lower() in query.lower():
            found.append((acronym, meaning))
    return found


def detect_domain_conflict(query: str) -> bool:
    """Detect if query might have conflicting domain interpretations."""
    has_company = len(extract_company_names(query)) > 0
    query_upper = query.upper()
    
    for reg_acronym in REGULATORY_ACRONYMS.keys():
        if reg_acronym in query_upper:
            # Regulatory acronym found without company context is fine
            # But if company context + legal acronym, it's a conflict
            return has_company
    
    return False


def expand_legal_context(query: str) -> str:
    """
    Expand query with legal context when company names and legal acronyms are present.
    This helps the retrieval system focus on the correct domain.
    """
    companies = extract_company_names(query)
    legal_terms = extract_legal_acronyms(query)
    
    if companies and legal_terms:
        # Add explicit legal context to help retrieval
        expansions = []
        for acronym, meaning in legal_terms:
            expansions.append(f"{acronym} ({meaning})")
        
        context_hint = (
            f"[LEGAL CONTEXT: This question is about {', '.join(expansions)} "
            f"in the context of {', '.join(companies)} contracts. "
            f"Focus on contractual/legal agreements, not regulatory filings.]"
        )
        return f"{query} {context_hint}"
    
    return query


def generate_clarification_response(query: str, companies: List[str], acronyms: List[Tuple[str, str]]) -> str:
    """Generate a clarification or scoped response for ambiguous queries."""
    if acronyms:
        acronym, meaning = acronyms[0]
        company_context = f"at {companies[0]}" if companies else "in general"
        
        return (
            f"**{acronym}** stands for **{meaning}**.\n\n"
            f"{company_context.title()}, an {meaning} is a legally binding contract that "
            f"restricts the sharing of confidential information between parties. "
            f"It typically covers proprietary data, trade secrets, business strategies, "
            f"and other sensitive information.\n\n"
            f"*Note: To provide specific clause details, I would need access to the actual "
            f"{companies[0] if companies else 'company'} {acronym} document in the knowledge base.*"
        )
    
    return None


def should_use_fallback_definition(similarity_scores: List[float], threshold: float = 0.5) -> bool:
    """Determine if we should use a fallback definition instead of retrieved content."""
    if not similarity_scores:
        return True
    
    max_score = max(similarity_scores)
    return max_score < threshold


class LegalQueryPreprocessor:
    """
    Preprocesses queries for legal domain correctness.
    Ensures acronyms are interpreted in the correct context.
    """
    
    def __init__(self):
        self.legal_acronyms = LEGAL_ACRONYMS
        self.regulatory_acronyms = REGULATORY_ACRONYMS
    
    def process(self, query: str) -> Dict:
        """
        Process a query and return enriched context.
        
        Returns:
            Dict with:
                - processed_query: Enhanced query for retrieval
                - companies: Detected company names
                - legal_terms: Detected legal acronyms
                - needs_legal_context: Whether to prefer legal interpretation
                - fallback_response: Pre-built response if retrieval fails
        """
        companies = extract_company_names(query)
        legal_terms = extract_legal_acronyms(query)
        has_conflict = detect_domain_conflict(query)
        
        processed_query = query
        if companies and legal_terms:
            processed_query = expand_legal_context(query)
        
        fallback = None
        if legal_terms:
            fallback = generate_clarification_response(query, companies, legal_terms)
        
        return {
            "original_query": query,
            "processed_query": processed_query,
            "companies": companies,
            "legal_terms": legal_terms,
            "needs_legal_context": bool(companies and legal_terms),
            "has_domain_conflict": has_conflict,
            "fallback_response": fallback
        }
