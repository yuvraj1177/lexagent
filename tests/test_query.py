
import pytest
from unittest.mock import MagicMock, patch
import query

# Mock response object
class MockResponse:
    def __init__(self, text, source_nodes=[]):
        self._text = text
        self.source_nodes = source_nodes

    def __str__(self):
        return self._text

@pytest.fixture
def mock_engine():
    with patch("query.init_engine") as mock_init:
        mock_engine_instance = MagicMock()
        mock_init.return_value = mock_engine_instance
        yield mock_engine_instance

def test_process_query_qa_intent(mock_engine):
    """Test QA query flow."""
    # Setup mock return
    mock_engine.query.return_value = MockResponse("This is the termination clause.", [])
    
    # Mock classifier to force "qa" (though we can let it run if model available, better to mock for unit test)
    with patch("query.classify_intent", return_value="qa"):
        result = query.process_query("What is termination?")
    
    assert result["answer"] == "I do not have enough information in the documents to answer this." # Because empty source nodes
    assert result["intent"] == "qa"
    assert result["citations"] == []

def test_process_query_with_citations(mock_engine):
    """Test response with citations."""
    # Create mock nodes
    node1 = MagicMock()
    node1.text = "Clause text..."
    node1.metadata = {"title": "Contract A"}
    node1.score = 0.8
    
    mock_engine.query.return_value = MockResponse("Here is the answer.", [node1])
    
    with patch("query.classify_intent", return_value="qa"):
        result = query.process_query("Query")
    
    assert "Here is the answer" in result["answer"]
    assert len(result["citations"]) == 1
    assert result["citations"][0]["title"] == "Contract A"
    assert result["warning"] is None

def test_guardrail_low_score(mock_engine):
    """Test low score warning."""
    node1 = MagicMock()
    node1.text = "Irrelevant text"
    node1.metadata = {"title": "Contract B"}
    node1.score = 0.3 # Low score
    
    mock_engine.query.return_value = MockResponse("Some answer", [node1])
    
    with patch("query.classify_intent", return_value="qa"):
        result = query.process_query("Query")
    
    assert "⚠️" in result["answer"] or "⚠️" in result["warning"]
