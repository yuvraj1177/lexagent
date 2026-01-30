
import pytest
import pandas as pd
import os
from ingest import load_cuad_data
from llama_index.core import Document

# Mock data
def create_mock_parquet(tmp_path):
    data = {
        "title": ["Contract A", "Contract A", "Contract B"],
        "context": ["This is contract A.", "This is contract A.", "This is contract B."],
        "qas": ["q1", "q2", "q3"] # Extra column
    }
    df = pd.DataFrame(data)
    file_path = tmp_path / "test_cuad.parquet"
    df.to_parquet(file_path)
    return str(file_path)

def test_load_cuad_data_deduplication(tmp_path):
    """Test that data is deduped by context."""
    file_path = create_mock_parquet(tmp_path)
    
    docs = load_cuad_data(file_path)
    
    assert len(docs) == 2
    assert isinstance(docs[0], Document)
    titles = sorted([d.metadata["title"] for d in docs])
    assert titles == ["Contract A", "Contract B"]

def test_load_cuad_data_content(tmp_path):
    """Test content is preserved."""
    file_path = create_mock_parquet(tmp_path)
    docs = load_cuad_data(file_path)
    
    # Find Contract B
    doc_b = next(d for d in docs if d.metadata["title"] == "Contract B")
    assert doc_b.text == "This is contract B."

def test_missing_file():
    """Test handling of missing file."""
    docs = load_cuad_data("non_existent.parquet")
    assert docs == []
