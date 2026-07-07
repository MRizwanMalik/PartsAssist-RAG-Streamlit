---
title: PartsAssist — Parts & Service RAG
emoji: 🔧
colorFrom: blue
colorTo: gray
sdk: streamlit
sdk_version: 1.28.0
app_file: app.py
pinned: false
license: mit
---

# README

## 🔧 PartsAssist — Electronics Parts & Service Intelligence

Search parts catalogs, repair procedures, and product safety notices with RAG, live APIs, and a production-grade chat interface.

---

## 📚 Table of Contents

- [📋 Introduction](#-introduction)
- [🌟 Key Features](#-key-features)
- [🗂️ Project Structure](#️-project-structure)
- [⚙️ Requirements](#️-requirements)
- [🚀 Getting Started](#-getting-started)
- [🔍 Usage](#-usage)
- [⚠️ Disclaimer](#️-disclaimer)
- [🤝 Development](#-development)
- [📬 Contact](#-contact)
- [📜 License](#-license)

---

## 📋 Introduction

**PartsAssist** is a production-style Retrieval-Augmented Generation (RAG) application for electronics parts and troubleshooting. It ingests Excel/CSV catalogs, searches a vector index with semantic embeddings, reranks results with a cross-encoder, and generates grounded answers using a **local Hugging Face LLM** — no paid API keys required.

Live data from **iFixit** repair guides and **OpenFDA** recalls enriches every query for real-world relevance.

---

## 🌟 Key Features

- 🔗 **Parts & symptom search** — Ask about part codes, symptoms, or repair steps in natural language.
- 🧠 **RAG + reranking** — FAISS bi-encoder retrieval + cross-encoder precision rerank.
- 📊 **Real open data** — UCI Computer Hardware specs + live iFixit device catalog.
- 🌐 **Live API grounding** — iFixit repair guides and FDA recall records per query.
- 💻 **Production UI** — Clean chat layout with citations; engineering controls in collapsed **System** panel.
- 🤖 **Local LLM** — Qwen2.5-0.5B Instruct (default), runs on CPU.
- 📁 **Catalog import** — Upload Excel/CSV BOM exports via sidebar.

---

## 🗂️ Project Structure

```text
01_panasonic_parts_rag/
├── app.py                      # Main Streamlit application (PartsAssist)
├── requirements.txt            # Python dependencies
├── vector_store.pkl            # Persisted index (created after rebuild)
├── sample_data/
│   ├── uci_computer_hardware_1990.csv
│   ├── ifixit_device_catalog.csv
│   └── DATA_ATTRIBUTION.md
├── .streamlit/
│   └── config.toml             # Production theme
└── README.md
```

> **Note:** Include the parent `shared/` folder when deploying to Hugging Face Spaces.

---

## ⚙️ Requirements

### Core Requirements

- **Python** 3.10+
- **Streamlit** — [Documentation](https://docs.streamlit.io/)
- **sentence-transformers** — Embeddings & cross-encoder reranker
- **faiss-cpu** — Vector similarity search
- **transformers** + **torch** — Local Hugging Face LLM
- **pandas** — Excel/CSV ingestion

### Optional

- **openpyxl** — Excel file support

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/MRizwanMalik/01_panasonic_parts_rag.git
cd 01_panasonic_parts_rag
```

### 2. Download Real Sample Data (from monorepo root)

```bash
pip install -r ../requirements_open_data.txt
python ../fetch_open_source_samples.py
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

### 5. Access the App

Open your browser at **http://localhost:8501**

---

## 🔍 Usage

1. Open the app — knowledge base loads automatically.
2. Type a question: *"What parts are needed for TV power supply repair?"*
3. View the **grounded answer** with **Sources** expander.
4. **Import catalogs** — Upload Excel/CSV files via the sidebar.
5. **System panel** (sidebar) — Rebuild index, tune retrieval, switch LLM.

---

## ⚠️ Disclaimer

- This is an **educational / portfolio** demonstration using open data and public APIs.
- Not affiliated with Panasonic or any OEM. Replace sample data with licensed client exports where applicable.
- FDA/iFixit data is for reference only — verify with official sources before action.

---

## 🤝 Development

Contributions are welcome! Ideas:

- Add multi-tenant catalog isolation
- Integrate ERP/BOM export pipelines
- Add citation links to live iFixit URLs
- GPU-accelerated embedding batch jobs

---

## 📬 Contact

**Muhammad Rizwan**

- 🔗 **LinkedIn:** [Muhammad Rizwan](https://www.linkedin.com/in/mrizwanmalik)
- 📧 **Email:** malikrizwancosc046@gmail.com
- 🐙 **GitHub:** [MRizwanMalik](https://github.com/MRizwanMalik)

---

## 📜 License

This project is licensed under the **MIT License**.

---

**Build smarter support tools!** 🔧
