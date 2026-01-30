"""
Tests for legal-grade identity validation.
"""

import pytest
from unittest.mock import MagicMock, patch
from identity_guard import (
    validate_contract_identity,
    compute_identity_confidence,
    anonymize_response,
    extract_titles_from_nodes,
    FULL_COMPARISON_MODE,
    PARTIAL_COMPARISON_MODE,
    BLOCKED_MODE
)


class MockNode:
    """Mock node for testing."""
    def __init__(self, title: str, text: str = "Test text", score: float = 0.8):
        self.metadata = {"title": title}
        self.text = text
        self.score = score


class TestIdentityGuard:
    """Tests for ContractIdentityGuard functionality."""
    
    def test_ambiguous_identity_blocks_comparison(self):
        """
        Query mentions two companies, only one exists in index.
        Expect refusal or partial comparison.
        """
        # Only one type of contract found (no distinct pair)
        nodes = [
            MockNode("Google Services Agreement"),
            MockNode("Google Services Agreement"),
            MockNode("Google Services Agreement"),
        ]
        
        result = validate_contract_identity(nodes, "Compare Google and Apple contracts")
        
        # Should NOT be full comparison mode
        assert result.mode != FULL_COMPARISON_MODE
        # Should be partial or blocked
        assert result.mode in [PARTIAL_COMPARISON_MODE, BLOCKED_MODE]
        
        # If partial, warning should be present
        if result.mode == PARTIAL_COMPARISON_MODE:
            assert result.warning_message is not None
            assert "identity" in result.warning_message.lower() or "verified" in result.warning_message.lower()
    
    def test_partial_comparison_language(self):
        """
        Ensure partial comparison output:
        - Does NOT mention company names
        - Mentions 'Document A / Document B'
        """
        # Two distinct contracts found but low confidence
        nodes = [
            MockNode("Google NDA"),
            MockNode("Uber Agreement"),
        ]
        
        result = validate_contract_identity(nodes, "Compare indemnification")
        
        # With only 1 occurrence each, confidence is low -> partial mode
        assert result.mode == PARTIAL_COMPARISON_MODE
        
        # Check document labels exist
        assert "Google NDA" in result.document_labels
        assert "Uber Agreement" in result.document_labels
        
        # Check anonymization
        test_response = "Google NDA has strict terms. Uber Agreement is more lenient."
        anonymized = anonymize_response(test_response, result.document_labels)
        
        # Company names should be replaced
        assert "Google NDA" not in anonymized or result.document_labels["Google NDA"] in anonymized
        assert "Document A" in anonymized or "Document B" in anonymized
    
    def test_full_comparison_allowed_with_high_confidence(self):
        """
        When contracts are clearly identified (multiple matches), full comparison is allowed.
        """
        nodes = [
            MockNode("Alpha Corp License Agreement"),
            MockNode("Alpha Corp License Agreement"),
            MockNode("Alpha Corp License Agreement"),
            MockNode("Beta Inc NDA"),
            MockNode("Beta Inc NDA"),
            MockNode("Beta Inc NDA"),
        ]
        
        result = validate_contract_identity(nodes, "Compare Alpha and Beta")
        
        # High confidence due to repeated matches
        assert result.mode == FULL_COMPARISON_MODE
        assert result.confidence_score >= 2
        assert len(result.distinct_contracts) == 2
    
    def test_blocked_when_no_documents_found(self):
        """
        When no documents are retrieved, comparison should be blocked.
        """
        nodes = []
        
        result = validate_contract_identity(nodes, "Compare contracts")
        
        assert result.mode == BLOCKED_MODE
        assert result.warning_message is not None
        assert "cannot" in result.warning_message.lower()
    
    def test_confidence_score_calculation(self):
        """Test confidence score computation logic."""
        # No titles
        confidence, titles = compute_identity_confidence([])
        assert confidence == 0
        assert titles == []
        
        # Single title, multiple occurrences
        confidence, titles = compute_identity_confidence(["Contract A", "Contract A", "Contract A"])
        assert confidence >= 1  # Strong match
        assert titles == ["Contract A"]
        
        # Two distinct titles with repeats
        confidence, titles = compute_identity_confidence([
            "Contract A", "Contract A",
            "Contract B", "Contract B"
        ])
        assert confidence >= 2


class TestAnonymization:
    """Tests for response anonymization."""
    
    def test_anonymize_replaces_titles(self):
        """Test that exact titles are replaced."""
        doc_labels = {
            "Google Cloud Agreement": "Document A",
            "Microsoft Azure Terms": "Document B"
        }
        
        text = "The Google Cloud Agreement states X. The Microsoft Azure Terms state Y."
        result = anonymize_response(text, doc_labels)
        
        assert "Document A" in result
        assert "Document B" in result
    
    def test_anonymize_handles_possessive(self):
        """Test that possessive forms are handled."""
        doc_labels = {
            "Acme Corp": "Document A"
        }
        
        text = "Acme's contract includes..."
        result = anonymize_response(text, doc_labels)
        
        # Should attempt to replace possessive
        assert "Acme's" not in result or "Document A" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
