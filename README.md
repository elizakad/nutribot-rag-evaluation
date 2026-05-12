# NutriBot RAG Evaluation

This repository contains the implementation and evaluation of two RAG (Retrieval-Augmented Generation) architectures for a Russian-language nutrition consultant:
1. **Baseline RAG** — a standard linear retrieval-and-generation pipeline
2. **Agentic RAG** — an advanced version built with LangGraph featuring validation loops and adaptive retrieval

The system answers user questions about nutrition, dietetics, and clinical nutrition based on authoritative Russian sources (clinical guidelines, textbooks, scientific articles).

## Project Structure
nutribot-rag-evaluation/
├── nutri_bot.ipynb # Main notebook with complete implementation
└── app.py # Flask application (optional deployment)
