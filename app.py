import streamlit as st
import pandas as pd
import random
import os
import re
import json
import time
import pdfplumber
import demoji  
from typing import TypedDict, List
from huggingface_hub import hf_hub_download
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from gigachat import GigaChat
from langgraph.graph import StateGraph, END

# --- EMOJI REMOVAL HELPER ---
def clean_ai_text(text):
    """Removes all emojis so the output looks strictly professional/human-written."""
    if not isinstance(text, str):
        return text
    return demoji.replace(text, "")

# =====================================================================
# 1. INITIALIZATION & GIGACHAT
# =====================================================================
st.set_page_config(page_title="NutriBot Dissertation Evaluation", layout="wide")
st.title("Evaluation System: Simple RAG vs LangGraph")

GIGACHAT_KEY = "MDE5ZGY4NGItZGY5Yi03OTFiLWE1ZWYtMzZiOGIyMmI5ODMxOmRhMTQzZjYyLTAxZWQtNDMzOS05ZDBlLTIzOGQ1NTc0NDZjOQ=="
INDEX_PATH = "./faiss_index"

def call_gigachat(prompt: str) -> str:
    try:
        # We add a tiny delay before every call to help avoid 429 errors
        time.sleep(1) 
        giga = GigaChat(credentials=GIGACHAT_KEY, verify_ssl_certs=False, scope="GIGACHAT_API_PERS")
        response = giga.chat(prompt)
        # Automatic emoji cleaning
        return clean_ai_text(response.choices[0].message.content)
    except Exception as e:
        return f"[GigaChat ERROR] {e}"

@st.cache_resource
def load_db():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    if os.path.exists(os.path.join(INDEX_PATH, "index.faiss")):
        return FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    return None

@st.cache_data
def load_questions():
    try:
        path = hf_hub_download(repo_id="Eliz777/nutri-questions-dataset", filename="questions_done.csv", repo_type="dataset")
        df = pd.read_csv(path, sep='\t')
        return df["question"].dropna().tolist()
    except Exception as e:
        st.error(f"Error: {e}")
        return []

db = load_db()
all_questions = load_questions()

# =====================================================================
# 2. LANGGRAPH SETUP
# =====================================================================
class AgentState(TypedDict):
    question: str
    context: List[str]
    answer: str

def retrieve(state):
    docs = db.similarity_search(state["question"], k=3)
    return {"context": [d.page_content for d in docs]}

def generate(state):
    context = "\n\n".join(state["context"])
    prompt = f"Ты врач-нутрициолог. Ответь профессионально, используя контекст:\n{context}\nВопрос: {state['question']}"
    return {"answer": call_gigachat(prompt)}

workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)
langgraph_app = workflow.compile()

# =====================================================================
# 3. COMPETITION LOGIC
# =====================================================================
def baseline_rag(question):
    docs = db.similarity_search(question, k=2)
    context = "\n\n".join([d.page_content for d in docs])
    prompt = f"Ответь кратко и профессионально по контексту:\n{context}\nВопрос: {question}"
    return call_gigachat(prompt)

# =====================================================================
# 4. UI RUNNER
# =====================================================================
if all_questions:
    st.sidebar.success(f"Questions Loaded: {len(all_questions)}")
    test_count = st.slider("Select batch size:", 3, 20, 5)

    if st.button("🚀 Run Battle (Clean Text Mode)"):
        sample = random.sample(all_questions, test_count)
        results = []
        progress = st.progress(0)

        for i, q in enumerate(sample):
            # 1. Run Simple RAG
            ans_a = baseline_rag(q)

            # 2. Pause to prevent GigaChat 429 error
            time.sleep(2) 

            # 3. Run LangGraph
            res = langgraph_app.invoke({"question": q, "context": [], "answer": ""})
            ans_b = res["answer"]

            results.append({"Question": q, "Simple RAG": ans_a, "LangGraph": ans_b})
            progress.progress((i + 1) / test_count)

            # 4. Small final pause between questions
            time.sleep(1)

        st.table(pd.DataFrame(results))
        st.success("Analysis complete. All emojis removed. API limits respected.")

