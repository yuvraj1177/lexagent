
import streamlit as st
import pandas as pd
import query
import time

st.set_page_config(page_title="LexAgent", page_icon="⚖️", layout="wide")

# Custom CSS - WCAG AA Compliant High Contrast
st.markdown("""
<style>
    .stChatInput {border-radius: 20px;}
    .reportview-container {background: #f5f7f9;}
    .sidebar .sidebar-content {background: #2c3e50; color: white;}
    h1 {color: #1a1a2e; font-family: 'Helvetica Neue', sans-serif;}
    
    /* Citation Card - High Contrast */
    .citation-box {
        background-color: #ffffff;
        padding: 16px;
        border-radius: 8px;
        margin-bottom: 12px;
        border-left: 4px solid #2563eb;
        box-shadow: 0 1px 3px rgba(0,0,0,0.12);
    }
    
    .citation-box b {
        color: #1e293b;
        font-size: 14px;
        font-weight: 600;
    }
    
    .citation-box span {
        color: #334155 !important;
        font-size: 13px !important;
        line-height: 1.5 !important;
        display: block;
        margin: 8px 0;
    }
    
    .citation-box small {
        color: #64748b;
        font-size: 12px;
        font-weight: 500;
    }
    
    /* Warning Box */
    .warning-box {
        background-color: #fef3c7;
        padding: 12px;
        border-radius: 6px;
        border-left: 4px solid #f59e0b;
        color: #92400e;
        font-weight: 500;
    }
    
    /* Identity Verification Badges */
    .identity-full {
        background: #dcfce7;
        color: #166534;
        padding: 8px 12px;
        border-radius: 6px;
        font-weight: 500;
    }
    
    .identity-partial {
        background: #fef3c7;
        color: #92400e;
        padding: 8px 12px;
        border-radius: 6px;
        font-weight: 500;
    }
    
    .identity-blocked {
        background: #fee2e2;
        color: #991b1b;
        padding: 8px 12px;
        border-radius: 6px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

st.title("⚖️ LexAgent: Contract Intelligence")

# Sidebar
with st.sidebar:
    st.header("Control Panel")
    mode = st.radio("Interaction Mode", ["Auto-Detect", "QA Mode", "Comparison Mode"])
    
    st.divider()
    st.info("💡 **Tip**: Ask 'Compare indentation in Google and Apple' to trigger comparison agent.")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Chat Interface")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask about your contracts..."):
        # User message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant Logic
        with st.chat_message("assistant"):
            with st.spinner("Analyzing contracts..."):
                # Call Query Engine
                try:
                    # We can force mode if needed in future, but currently auto-detect
                    result = query.process_query(prompt)
                    
                    response_text = result["answer"]
                    citations = result["citations"]
                    timing = result["latency"]
                    intent = result["intent"]
                    
                    st.markdown(response_text)
                    
                    # Save context for citations column
                    st.session_state.last_citations = citations
                    st.session_state.last_timing = timing
                    st.session_state.last_intent = intent
                    st.session_state.last_identity_mode = result.get("identity_mode")
                    
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                
                except Exception as e:
                    st.error(f"Error: {e}")

with col2:
    st.subheader("Analysis & Citations")
    
    if "last_citations" in st.session_state:
        # Debug / Meta Info
        st.caption(f"**Intent Detected:** `{st.session_state.last_intent}`")
        st.caption(f"**Latency:** `{st.session_state.last_timing}s`")
        
        # Identity Mode Warning
        identity_mode = st.session_state.get("last_identity_mode")
        if identity_mode == "partial":
            st.warning("⚠️ **PARTIAL COMPARISON** - Contract identity could not be fully verified. Documents are referred to as Document A, Document B, etc.")
        elif identity_mode == "blocked":
            st.error("🚫 **COMPARISON BLOCKED** - Contract identity could not be verified. Please specify contracts explicitly.")
        elif identity_mode == "full":
            st.success("✅ Contract identity verified for this comparison.")
        
        # Citations
        citations = st.session_state.last_citations
        if citations:
            st.markdown("### 📚 Source Citations")
            for cit in citations:
                score = cit.get('score')
                score_text = f"{score:.2f}" if score is not None else "N/A"
                title = cit.get('title', 'Unknown')
                text = cit.get('text', '')[:250] + "..." if len(cit.get('text', '')) > 250 else cit.get('text', '')
                
                st.markdown(f"""
<div class="citation-box">
    <b>[{cit['id']}] {title}</b><br>
    <span style="font-size:0.9em; font-style:italic;">"{text}"</span><br>
    <small>Relevance: {score_text}</small>
</div>
                """, unsafe_allow_html=True)
        else:
            st.info("No direct citations used.")
    else:
        st.markdown("*Citations will appear here after a query.*")
