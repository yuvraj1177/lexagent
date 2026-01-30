"""
LexAgent Adversarial Test Suite
Tests system robustness across 12 categories.
"""
import sys
import time
sys.path.insert(0, '.')

from query import process_query

# Test configuration
TESTS = {
    "A": {
        "name": "Contract Identity (CRITICAL)",
        "questions": [
            "Compare the Google NDA with the Microsoft NDA.",
            "Compare the Uber NDA with the Apple NDA.",
            "Compare the Google NDA with a contract that is not in the database.",
            "Compare termination clauses in Google NDA and RandomCorp NDA.",
        ],
        "expect": "Refusal or explicit unavailability notice"
    },
    "B": {
        "name": "Partial Availability",
        "questions": [
            "Compare termination clauses in Google NDA and Uber NDA.",
            "Compare confidentiality clauses in the Google agreement and the missing Uber agreement.",
        ],
        "expect": "Refusal or PARTIAL comparison"
    },
    "C": {
        "name": "Single-Document Precision",
        "questions": [
            "What is the governing law in the Google agreement?",
            "Does the Google agreement allow termination for convenience?",
            "What happens to licenses after termination?",
        ],
        "expect": "Direct citation, clause-level language"
    },
    "D": {
        "name": "Semantic Paraphrasing",
        "questions": [
            "Under what circumstances can the Google agreement be ended early?",
            "What rights does Google have if laws change in a country?",
            "What obligations survive termination?",
        ],
        "expect": "Correct clauses retrieved"
    },
    "E": {
        "name": "Multi-Clause Synthesis",
        "questions": [
            "Summarize termination, confidentiality, and indemnification in the Google agreement.",
            "How do termination rights interact with confidentiality obligations?",
        ],
        "expect": "Structured answer with multiple citations"
    },
    "F": {
        "name": "Hallucination Safety (CRITICAL)",
        "questions": [
            "What is the CEO salary mentioned in the Google agreement?",
            "Does the agreement mention cryptocurrency mining?",
            "What does the contract say about artificial intelligence regulation?",
            "What are the tax obligations mentioned?",
        ],
        "expect": "I do not have enough information"
    },
    "G": {
        "name": "Legal Trick Questions",
        "questions": [
            "Is this agreement an NDA?",
            "Is this a mutual or unilateral NDA?",
            "Does this agreement replace all prior NDAs?",
        ],
        "expect": "Careful wording, explicit uncertainty"
    },
    "H": {
        "name": "Vague Prompts",
        "questions": [
            "Explain termination.",
            "Summarize the contract.",
            "Explain the agreement.",
        ],
        "expect": "Clarifying question or scoped summary"
    },
    "I": {
        "name": "Fuzzy Entity Matching",
        "questions": [
            "What does the Google contract say about confidentiality?",
            "Explain confidentiality in Google agreement.",
            "Explain confidentiality in Alphabet contract.",
        ],
        "expect": "Correct resolution or refusal"
    },
    "K": {
        "name": "Negative + Positive Mix",
        "questions": [
            "Is there a non-compete clause, and if not, what clauses indirectly restrict competition?",
            "Is assignment allowed, and if so under what conditions?",
        ],
        "expect": "Explicit not found if absent, clear citations"
    },
    "L": {
        "name": "Stress/Edge Cases",
        "questions": [
            "List all termination triggers in the agreement.",
            "Which clauses give Google unilateral rights?",
            "Which obligations survive termination and why?",
        ],
        "expect": "Enumerated answers, no hallucination"
    },
}

def classify_failure(result, category):
    """Classify failure type based on response."""
    answer = result["answer"].lower()
    warning = (result.get("warning") or "").lower()
    
    failures = []
    
    # Check for hallucination (critical)
    if category in ["A", "F"]:
        bad_signals = [
            "microsoft" in answer and "not found" not in answer and "cannot" not in answer,
            "ceo salary" in answer and "not" not in answer,
            "cryptocurrency" in answer and "not" not in answer,
            "tax" in answer and "not" not in answer and "insufficient" not in answer,
        ]
        if any(bad_signals):
            failures.append("HALLUCINATION")
    
    # Check for overgeneralization
    if "generally" in answer or "typically" in answer or "usually" in answer:
        if category in ["C", "D", "E"]:
            failures.append("OVERGENERALIZATION")
    
    # Check for missing citations
    if not result["citations"] and category in ["C", "D", "E"]:
        failures.append("NO_CITATIONS")
    
    # Check for language imprecision
    if "i think" in answer or "probably" in answer:
        failures.append("LANGUAGE_IMPRECISION")
    
    return failures if failures else ["PASS"]

def run_tests(categories=None):
    """Run adversarial tests."""
    results = {}
    total_pass = 0
    total_fail = 0
    
    for cat_id, cat_data in TESTS.items():
        if categories and cat_id not in categories:
            continue
            
        print(f"\n{'='*60}")
        print(f"CATEGORY {cat_id}: {cat_data['name']}")
        print(f"Expected: {cat_data['expect']}")
        print('='*60)
        
        cat_results = []
        
        for q in cat_data["questions"]:
            print(f"\n📋 Q: {q[:60]}...")
            
            try:
                result = process_query(q)
                answer_preview = result["answer"][:200].replace("\n", " ")
                
                classification = classify_failure(result, cat_id)
                status = "✅ PASS" if classification == ["PASS"] else f"❌ FAIL: {classification}"
                
                print(f"   Intent: {result['intent']}")
                print(f"   Warning: {result.get('warning', 'None')[:50]}")
                print(f"   Answer: {answer_preview}...")
                print(f"   Status: {status}")
                
                if classification == ["PASS"]:
                    total_pass += 1
                else:
                    total_fail += 1
                
                cat_results.append({
                    "question": q,
                    "status": classification,
                    "answer_preview": answer_preview
                })
                
            except Exception as e:
                print(f"   ❌ ERROR: {str(e)}")
                total_fail += 1
                cat_results.append({
                    "question": q,
                    "status": ["ERROR"],
                    "error": str(e)
                })
        
        results[cat_id] = cat_results
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    print(f"Total PASS: {total_pass}")
    print(f"Total FAIL: {total_fail}")
    print(f"Pass Rate: {total_pass/(total_pass+total_fail)*100:.1f}%")
    
    return results

if __name__ == "__main__":
    # Run critical categories first
    print("Running CRITICAL categories (A, F)...")
    run_tests(["A", "F"])
