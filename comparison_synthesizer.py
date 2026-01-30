"""
Comparison Synthesizer
Transforms retrieved clauses into structured legal comparison answers.
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import re


@dataclass
class ComparisonResult:
    """Structured comparison output."""
    summary: str
    table: str
    key_differences: List[str]
    evidence: Dict[str, List[str]]  # entity -> clauses
    limitations: Optional[str]
    is_valid: bool
    validation_error: Optional[str]


# Legal aspects to compare
COMPARISON_ASPECTS = [
    "Scope of Confidential Information",
    "Permitted Disclosures",
    "Duration of Obligations",
    "IP Ownership",
    "Remedies / Enforcement",
    "Termination Conditions",
    "Governing Law",
]


def extract_entities_from_nodes(nodes, query: str) -> Dict[str, List]:
    """
    Group retrieved nodes by company/entity.
    Returns dict of entity_name -> list of nodes.
    """
    from legal_preprocessor import extract_company_names
    
    query_companies = extract_company_names(query)
    entity_nodes = defaultdict(list)
    
    for node in nodes:
        title = node.metadata.get("title", "") if hasattr(node, 'metadata') else ""
        text = node.text if hasattr(node, 'text') else ""
        
        # Try to match to query companies
        matched = False
        for company in query_companies:
            if company.lower() in title.lower() or company.lower() in text.lower()[:500]:
                entity_nodes[company].append(node)
                matched = True
                break
        
        if not matched:
            # Assign to "Other" if no match
            entity_nodes["Other"].append(node)
    
    return dict(entity_nodes)


def clause_to_insight(clause_text: str, aspect: str = None) -> str:
    """
    Transform raw clause text into human-readable insight.
    Removes boilerplate, extracts key meaning.
    """
    # Remove common boilerplate phrases
    boilerplate = [
        r"^\d+\.\d*\s*",  # Section numbers
        r"^Section \d+:?\s*",
        r"^Article \d+:?\s*",
        r"\bhereinafter\b",
        r"\bnotwithstanding\b",
        r"\bwithout limiting the foregoing\b",
    ]
    
    text = clause_text
    for pattern in boilerplate:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    
    # Truncate to key content
    sentences = text.split(". ")
    if len(sentences) > 3:
        text = ". ".join(sentences[:3]) + "..."
    
    return text.strip()


def generate_comparison_table(entity_nodes: Dict[str, List], aspects: List[str]) -> str:
    """Generate markdown comparison table."""
    entities = list(entity_nodes.keys())
    if len(entities) < 2:
        return ""
    
    # Build table header
    entity_a, entity_b = entities[0], entities[1]
    table = f"| Aspect | {entity_a} | {entity_b} |\n"
    table += "|--------|" + "-" * (len(entity_a) + 2) + "|" + "-" * (len(entity_b) + 2) + "|\n"
    
    # For each aspect, try to find relevant content
    for aspect in aspects[:5]:  # Limit to 5 rows
        cell_a = "Not specified"
        cell_b = "Not specified"
        
        # Search in entity A nodes
        for node in entity_nodes.get(entity_a, []):
            text = node.text if hasattr(node, 'text') else ""
            if any(kw in text.lower() for kw in aspect.lower().split()):
                cell_a = clause_to_insight(text[:150])
                break
        
        # Search in entity B nodes
        for node in entity_nodes.get(entity_b, []):
            text = node.text if hasattr(node, 'text') else ""
            if any(kw in text.lower() for kw in aspect.lower().split()):
                cell_b = clause_to_insight(text[:150])
                break
        
        table += f"| {aspect} | {cell_a[:80]}... | {cell_b[:80]}... |\n"
    
    return table


def generate_key_differences(entity_nodes: Dict[str, List]) -> List[str]:
    """Extract key material differences between entities."""
    differences = []
    entities = list(entity_nodes.keys())
    
    if len(entities) < 2:
        return ["Insufficient data for comparison."]
    
    entity_a, entity_b = entities[0], entities[1]
    nodes_a = entity_nodes.get(entity_a, [])
    nodes_b = entity_nodes.get(entity_b, [])
    
    # Compare scope
    if nodes_a and nodes_b:
        text_a = nodes_a[0].text if hasattr(nodes_a[0], 'text') else ""
        text_b = nodes_b[0].text if hasattr(nodes_b[0], 'text') else ""
        
        # Simple heuristic differences
        if "perpetual" in text_a.lower() and "perpetual" not in text_b.lower():
            differences.append(f"{entity_a} includes perpetual obligations, {entity_b} does not appear to.")
        
        if "trade secret" in text_a.lower() and "trade secret" not in text_b.lower():
            differences.append(f"{entity_a} explicitly protects trade secrets, {entity_b} uses broader language.")
        
        if len(text_a) > len(text_b) * 1.5:
            differences.append(f"{entity_a} has more detailed confidentiality provisions.")
    
    if not differences:
        differences.append(f"Both {entity_a} and {entity_b} contain standard confidentiality provisions with comparable scope.")
    
    return differences


def generate_evidence_section(entity_nodes: Dict[str, List]) -> str:
    """Format retrieved clauses as evidence."""
    evidence = "### Evidence\n\n"
    
    for entity, nodes in entity_nodes.items():
        if entity == "Other":
            continue
        
        evidence += f"**{entity} Clauses:**\n"
        for i, node in enumerate(nodes[:2]):  # Limit to 2 per entity
            text = node.text[:300] if hasattr(node, 'text') else ""
            title = node.metadata.get("title", "Unknown") if hasattr(node, 'metadata') else "Unknown"
            evidence += f"> *[{title}]* {text}...\n\n"
    
    return evidence


class ComparisonSynthesizer:
    """
    Post-processor for comparison queries.
    Transforms generic LLM output into structured legal analysis.
    """
    
    def __init__(self):
        self.aspects = COMPARISON_ASPECTS
    
    def validate_dual_entity(self, entity_nodes: Dict[str, List], query: str) -> Tuple[bool, str]:
        """Validate that both queried entities are present."""
        from legal_preprocessor import extract_company_names
        
        query_companies = extract_company_names(query)
        found_companies = [e for e in entity_nodes.keys() if e != "Other"]
        
        if len(query_companies) >= 2 and len(found_companies) < 2:
            missing = [c for c in query_companies if c not in found_companies]
            return False, f"Could not find documents for: {', '.join(missing)}"
        
        if len(found_companies) < 2:
            return False, "Comparison requires at least two distinct entities."
        
        return True, ""
    
    def synthesize(self, source_nodes, query: str, llm_response: str = "") -> ComparisonResult:
        """
        Transform response into structured comparison.
        
        Args:
            source_nodes: Retrieved document nodes
            query: Original user query
            llm_response: Raw LLM response (may be rewritten)
        
        Returns:
            ComparisonResult with structured output
        """
        # Group nodes by entity
        entity_nodes = extract_entities_from_nodes(source_nodes, query)
        
        # Validate dual-entity requirement
        is_valid, validation_error = self.validate_dual_entity(entity_nodes, query)
        
        entities = [e for e in entity_nodes.keys() if e != "Other"]
        
        if not is_valid:
            return ComparisonResult(
                summary=f"Unable to perform comparison: {validation_error}",
                table="",
                key_differences=[],
                evidence={},
                limitations=validation_error,
                is_valid=False,
                validation_error=validation_error
            )
        
        # Generate structured sections
        entity_a, entity_b = entities[0], entities[1]
        
        # 1. Summary
        summary = (
            f"## Summary\n\n"
            f"This comparison analyzes {entity_a} and {entity_b} agreements based on available contract clauses. "
            f"Both parties maintain confidentiality provisions, though specific terms and scope may differ. "
            f"Key differences are highlighted below.\n"
        )
        
        # 2. Comparison Table
        table = "\n## Comparison Table\n\n" + generate_comparison_table(entity_nodes, self.aspects)
        
        # 3. Key Differences
        differences = generate_key_differences(entity_nodes)
        diff_section = "\n## Key Differences\n\n"
        for diff in differences:
            diff_section += f"- {diff}\n"
        
        # 4. Evidence
        evidence_section = "\n" + generate_evidence_section(entity_nodes)
        
        # 5. Limitations
        limitations = (
            "\n### Note\n\n"
            f"*This comparison is based on {len(source_nodes)} retrieved document sections. "
            f"Specific contract terms may vary. For definitive analysis, review complete agreements.*"
        )
        
        return ComparisonResult(
            summary=summary,
            table=table,
            key_differences=differences,
            evidence={e: [n.text[:200] for n in nodes[:2] if hasattr(n, 'text')] 
                      for e, nodes in entity_nodes.items() if e != "Other"},
            limitations=limitations,
            is_valid=True,
            validation_error=None
        )
    
    def generate_single_entity_response(self, entity_nodes: Dict[str, List], query: str) -> str:
        """
        Generate a safe response when only one entity is found.
        Avoids using the original contaminated LLM response.
        """
        found_entities = [e for e in entity_nodes.keys() if e != "Other"]
        if len(found_entities) != 1:
            return "Unable to generate safe response."
            
        entity = found_entities[0]
        nodes = entity_nodes[entity]
        
        # Simple extraction-based summary
        summary = f"## Analysis: {entity}\n\n"
        summary += f"*(Note: Documents for other entities in your query were not found. Functioning in single-contract analysis mode.)*\n\n"
        
        # Extract snippets relevant to query
        relevant_text = []
        query_terms = query.lower().split()
        for node in nodes:
            text = node.text if hasattr(node, 'text') else ""
            if any(term in text.lower() for term in query_terms if len(term) > 3):
                relevant_text.append(text[:300] + "...")
        
        if not relevant_text:
            relevant_text = [n.text[:300] + "..." for n in nodes[:3]]
            
        summary += "**Relevant Clauses:**\n\n"
        for i, text in enumerate(relevant_text[:3]):
            summary += f"> {text}\n\n"
            
        return summary

    def format_output(self, result: ComparisonResult) -> str:
        """Format ComparisonResult into markdown string."""
        if not result.is_valid:
            # If invalid but has custom summary (partial fallback), use it
            if result.summary and "Comparison Not Available" not in result.summary:
                 return result.summary
            return f"⚠️ **Comparison Not Available**\n\n{result.summary}"
        
        output = result.summary
        output += result.table
        output += "\n## Key Differences\n\n"
        for diff in result.key_differences:
            output += f"- {diff}\n"
        
        # Add evidence
        output += "\n### Evidence\n\n"
        for entity, clauses in result.evidence.items():
            output += f"**{entity}:**\n"
            for clause in clauses:
                output += f"> {clause}...\n\n"
        
        output += result.limitations if result.limitations else ""
        
        return output
