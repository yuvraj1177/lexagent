
import json
import pandas as pd
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
)
from datasets import Dataset
from llama_index.core import Settings
from agent import get_agent_engine
import config

# Ragas uses OpenAI by default. 
# We need to configure it to use Ollama/Local embeddings if possible.
# Ragas v0.1+ supports custom LLMs/Embeddings via LangChain wrappers.

from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings

def run_eval():
    print("Loading Evaluation Set...")
    try:
        with open("eval/eval_dataset.json", "r") as f:
            eval_data = json.load(f)
    except FileNotFoundError:
        print("Eval dataset not found. Run build_eval_set.py first.")
        return

    # Prepare for RAGAS
    # We need to run the Agent on these questions to get 'answer' and 'contexts'
    
    agent = get_agent_engine()
    
    questions = [x["question"] for x in eval_data]
    ground_truths = [[x["ground_truth"]] for x in eval_data] # Ragas expects list of list of strings
    
    answers = []
    contexts = []
    
    print(f"Running inference on {len(questions)} items...")
    
    for q in questions:
        response = agent.query(q)
        answers.append(str(response))
        # Extract retrieval contexts
        ctxs = [n.node.get_text() for n in response.source_nodes]
        contexts.append(ctxs)
        
    # Build Dataset
    data_dict = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(data_dict)
    
    # Configure Ragas with Local Models
    # Note: Ragas heavily optimized for OpenAI. Local models might give wonky scores or timeout.
    # We wrap Ollama.
    
    langchain_llm = Ollama(model=config.LLM_MODEL)
    langchain_embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL_NAME)
    
    # Inject into Ragas
    # As of recent Ragas versions, you pass llm/embeddings to evaluate() or metrics
    
    print("Starting RAGAS evaluation...")
    results = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
        ],
        llm=langchain_llm,
        embeddings=langchain_embeddings
    )
    
    print("\nEvaluation Results:")
    print(results)
    
    # Save
    results.to_pandas().to_csv("eval/results.csv")
    print("Saved results to eval/results.csv")

if __name__ == "__main__":
    run_eval()
