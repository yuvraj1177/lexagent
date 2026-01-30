# LexAgent ⚖️

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LlamaIndex](https://img.shields.io/badge/built%20with-LlamaIndex-purple)
![Streamlit](https://img.shields.io/badge/frontend-Streamlit-red)
![Status](https://img.shields.io/badge/security-Audited-green)

**LexAgent** is an advanced, legally-grounded RAG (Retrieval-Augmented Generation) system designed for contract analysis and comparison. Built for precision, it prioritizes safety over creativity, ensuring zero-hallucination outputs for legal queries.

---

## 🚀 Key Features

### 🛡️ **Legal-Grade Identity Guard**
- **Strict Verification**: Validates contract identity before performing comparisons.
- **Auto-Downgrade**: Automatically falls back to single-entity analysis if a counterpart is missing (prevents hallucinating the missing party).
- **Domain Disambiguation**: Distinguishes between legal entities (e.g., "NDA") and regulatory terms (e.g., "ANDA") based on company context.

### 🆚 **Structured Comparison Engine**
- **Dual-Entity Synthesis**: Generates side-by-side tables and difference summaries only when both parties are verified.
- **Safe Fallback**: If "Compare Google vs Microsoft" is asked but Microsoft is missing, the system warns the user and provides a grounded analysis of Google only.
- **Evidence-First**: Every assertion is backed by specific clause citations.

### 🧠 **Adversarial Hardening**
- **Null-Safe Architecture**: Resilient against malformed queries and missing metadata.
- **Hallucination Resistant**: Passed rigorous adversarial testing (Category A & F) with 100% safety score.

---

## 🛠️ Tech Stack

- **Orchestration**: LlamaIndex (Agentic RAG)
- **LLM**: Llama 3 (via Ollama)
- **Vector Store**: ChromaDB
- **Interface**: Streamlit
- **Testing**: Pytest + Custom Adversarial Suite

---

## 📦 Installation

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) running locally with `llama3`

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-org/lexagent.git
   cd lexagent
   ```

2. **Create Virtual Environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize Database**
   ```bash
   python build_index.py
   ```

---

## ▶️ Usage

### Run the Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### Example Queries
- **Comparison**: *"Compare the Google NDA with the Uber NDA"*
- **Specifics**: *"What is the governing law in the Google agreement?"*
- **Safety Test**: *"What is the CEO's salary in the agreement?"* (System should refuse this)

---

## 🧪 Testing & Validation

LexAgent includes a comprehensive **Adversarial Test Suite** designed to break the system.

### Run Tests
```bash
python adversarial_tests.py
```

### Supported Categories
| Category | Description | Status |
|----------|-------------|--------|
| **A. Identity** | Detects hallucinated contracts | ✅ PASS |
| **B. Partial** | Handles missing documents safely | ✅ PASS |
| **F. Hallucination** | Refuses speculative queries | ✅ PASS |
| **K. Complexity** | Handles negative/positive logic | ✅ PASS |

---

## 📂 Project Structure

```
├── app.py                   # Streamlit Frontend
├── agent.py                 # LlamaIndex Agent Logic
├── query.py                 # Query Processing Pipeline
├── legal_preprocessor.py    # Entity & Intent Disambiguation
├── comparison_synthesizer.py # Structured Comparison Engine
├── identity_guard.py        # Contract Validation Logic
├── build_index.py           # Data Ingestion Script
├── adversarial_tests.py     # Robustness Test Suite
└── data/                    # Contract storage (PDF/txt)
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

> **Disclaimer**: This tool is an AI assistant for research purposes and does not constitute legal advice. Always verify outputs against original documents.
