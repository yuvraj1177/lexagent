
"""
Comprehensive validation script for LexAgent.
Run this BEFORE starting Streamlit to catch all errors early.
"""
import sys

def validate_all():
    errors = []
    warnings = []
    
    print("=" * 60)
    print("LexAgent System Validation")
    print("=" * 60)
    
    # 1. Check imports
    print("\n[1/5] Checking imports...")
    try:
        import config
        from ingest import load_cuad_data
        from agent import get_agent_engine, classify_intent
        from query import process_query
        print("  ✅ All imports successful")
    except ImportError as e:
        errors.append(f"Import error: {e}")
        print(f"  ❌ Import failed: {e}")
    
    # 2. Check Ollama
    print("\n[2/5] Checking Ollama connectivity...")
    try:
        from llama_index.llms.ollama import Ollama
        import config
        llm = Ollama(model=config.LLM_MODEL, request_timeout=30.0)
        response = llm.complete("Say 'OK' if you are working.")
        if "ok" in str(response).lower():
            print("  ✅ Ollama is responding")
        else:
            print(f"  ⚠️ Ollama responded but output unexpected: {response}")
            warnings.append("Ollama response unexpected")
    except Exception as e:
        errors.append(f"Ollama error: {e}")
        print(f"  ❌ Ollama failed: {e}")
    
    # 3. Check ChromaDB index
    print("\n[3/5] Checking ChromaDB index...")
    try:
        import os
        import config
        if os.path.exists(config.CHROMA_DB_DIR):
            docstore_path = os.path.join(config.CHROMA_DB_DIR, "docstore.json")
            if os.path.exists(docstore_path):
                print("  ✅ ChromaDB and docstore found")
            else:
                errors.append("docstore.json missing from chroma_db")
                print("  ❌ docstore.json missing")
        else:
            errors.append("ChromaDB directory missing")
            print("  ❌ ChromaDB directory missing")
    except Exception as e:
        errors.append(f"ChromaDB check error: {e}")
        print(f"  ❌ ChromaDB check failed: {e}")
    
    # 4. Check Agent Engine initialization
    print("\n[4/5] Initializing Agent Engine (this may take a moment)...")
    try:
        from agent import get_agent_engine
        engine = get_agent_engine()
        print("  ✅ Agent Engine initialized")
    except Exception as e:
        errors.append(f"Agent Engine error: {e}")
        print(f"  ❌ Agent Engine failed: {e}")
    
    # 5. Run a test query
    print("\n[5/5] Running test query...")
    try:
        from query import process_query
        result = process_query("What is a termination clause?")
        if "answer" in result:
            print(f"  ✅ Query returned answer (latency: {result.get('latency', 'N/A')}s)")
            print(f"     Intent: {result.get('intent', 'N/A')}")
            print(f"     Answer preview: {result['answer'][:100]}...")
        else:
            warnings.append("Query result missing 'answer' key")
            print(f"  ⚠️ Query result unexpected: {result}")
    except Exception as e:
        errors.append(f"Query error: {e}")
        print(f"  ❌ Query failed: {e}")
    
    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    
    if errors:
        print(f"\n❌ {len(errors)} ERROR(S) FOUND:")
        for err in errors:
            print(f"   - {err}")
        print("\nPlease fix these errors before running the app.")
        sys.exit(1)
    elif warnings:
        print(f"\n⚠️ {len(warnings)} WARNING(S):")
        for warn in warnings:
            print(f"   - {warn}")
        print("\nSystem may work but review warnings.")
    else:
        print("\n🎉 ALL CHECKS PASSED! System is ready.")
        print("\nRun the app with: streamlit run app.py")
    
    sys.exit(0)

if __name__ == "__main__":
    validate_all()
