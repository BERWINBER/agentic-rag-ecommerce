# 🛍️ Agentic RAG E-Commerce Assistant

An intelligent, local-first e-commerce shopping assistant using a decoupled architecture powered by **Microsoft AutoGen (v0.4)**, **FastAPI**, and **Streamlit**. 

The system operates as an interactive agentic loop: it uses semantic retrieval (ChromaDB) for qualitative context alongside strict structured verification (SQLite) for pricing and stock numbers.

---

## 📁 Project Structure

As shown in `image_2b675e.png`, your directory layout should match this structure:

```text
├── .agentic_rag/             # Python Virtual Environment
├── backend/
│   └── backend_main.py       # FastAPI server & AutoGen agent orchestrator
├── db/
│   ├── descriptive_db/       # Unstructured vector database folder
│   │   ├── chroma_db/        # Persistent Chroma DB storage data
│   │   ├── text_db.py        # Reference notes/text sources
│   │   └── vector_db.py      # Python script to initialize & populate ChromaDB
│   └── sql_product_db/       # Relational database folder
│       ├── products.db       # SQLite generated database binary
│       └── sql_db.py         # Python script to initialize & populate SQLite
├── frontend/
│   └── frontend.py           # Streamlit UI chat interface
├── test/
│   ├── main.py
│   └── main1.py
├── architecture-diagram.png
└── requirements.txt          # Shared dependencies list