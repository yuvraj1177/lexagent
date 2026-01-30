
import json
import pandas as pd
from datasets import Dataset 
import config

def build_eval_set():
    """
    Constructs a small evaluation dataset from the CUAD data.
    Since we don't have ground truth Q&A pairs easily mapped in the parquet (only text),
    we will simulate or manually create a few examples for demonstration, 
    OR try to extract if the parquet actually has Q/A columns hidden.
    
    The CUAD dataset usually comes with Q/A.
    Our processed parquet only has 'title' and 'context'.
    
    For a portfolio project, we can manually define a few golden pairs 
    based on the contexts we know exist (e.g. from inspection).
    """
    
    # Let's load a few contexts
    df = pd.read_parquet(config.DATA_FILE)
    samples = df.head(5).to_dict('records')
    
    # Dummy Golden set for demonstration if we can't extract real QAs
    # Ideally we would have preserved QAs during ingest if available.
    # But 0000.parquet was just text.
    
    eval_data = {
        "question": [],
        "ground_truth": [], # RAGAS expects 'ground_truth' as string or list of strings
        "contexts": [] # RAGAS expects list of strings for retrieved contexts (filled during run)
                       # BUT for 'ground_truth' dataset creation, we just need Q and GT.
                       # RAGAS metrics like Context Precision need 'ground_truth'.
    }
    
    # We will generate synthetic questions for the first few contracts.
    # In a real scenario, use an LLM to generate Q/A pairs from the context (Synthetic Data Generation).
    
    print("Generating synthetic evaluation set using LlamaIndex/LLM...")
    from llama_index.core import Document
    from llama_index.core.evaluation import DatasetGenerator
    from llama_index.llms.ollama import Ollama
    
    llm = Ollama(model=config.LLM_MODEL, request_timeout=300.0)
    
    documents = [Document(text=s["context"][:2000], metadata={"title": s["title"]}) for s in samples]
    
    question_gen_query = "You are a legal expert. Generate 1 specific question about this contract clause. Output only the question."
    
    # Simple manual generation loop to avoid complex dependencies
    final_dataset = []
    
    for doc in documents:
        prompt = f"Context: {doc.text}\n\nGenerate a specific legal question that can be answered by the text above. Question:"
        question = llm.complete(prompt).text.strip()
        
        prompt_ans = f"Context: {doc.text}\n\nQuestion: {question}\n\nAnswer the question using ONLY the context. Answer:"
        answer = llm.complete(prompt_ans).text.strip()
        
        final_dataset.append({
            "question": question,
            "ground_truth": answer, # RAGAS expects this to be the reference answer
            "reference_context": doc.text # Store for reference
        })
        print(f"Generated Q: {question}")

    # Save to json
    with open("eval/eval_dataset.json", "w") as f:
        json.dump(final_dataset, f, indent=2)
        
    print(f"Saved {len(final_dataset)} evaluation samples to eval/eval_dataset.json")

if __name__ == "__main__":
    build_eval_set()
