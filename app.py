"""
Electronics parts & troubleshooting RAG — local HF model + live iFixit/OpenFDA grounding.
"""
from __future__ import annotations

import io
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.hf_cache import ensure_hf_cache_writable

ensure_hf_cache_writable()

import faiss
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import CrossEncoder, SentenceTransformer

from shared.production_ui import (
    admin_panel,
    app_footer,
    app_header,
    configure_page,
    loading,
    render_citations,
    sidebar_brand,
    status_row,
)
from shared.live_data import fetch_ifixit_guides, fetch_openfda_recalls
from shared.local_llm import MODEL_CATALOG, DEFAULT_MODEL_KEY, rag_generate
from shared.streamlit_llm import admin_model_picker, get_llm

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "sample_data"
STORE_PATH = BASE_DIR / "vector_store.pkl"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

SYSTEM_PROMPT = (
    "You are a senior electronics support assistant. Answer ONLY using the retrieved parts/troubleshooting "
    "context (BOM rows, iFixit guides, FDA recalls). If the answer is not in the context, say so and suggest "
    "which part codes or symptoms to check. Be concise and actionable."
)


def _table_file_to_documents(file_bytes: bytes, filename: str) -> list[str]:
    docs: list[str] = []
    lower = filename.lower()
    if lower.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
        sheets = [("default", df)]
    else:
        xl = pd.ExcelFile(io.BytesIO(file_bytes))
        sheets = [(sheet, pd.read_excel(xl, sheet_name=sheet)) for sheet in xl.sheet_names]
    for sheet_name, df in sheets:
        df = df.fillna("")
        for i, row in df.iterrows():
            parts = [f"{col}: {row[col]}" for col in df.columns if str(row[col]).strip()]
            text = f"Source file: {filename} | Sheet: {sheet_name} | Row {i+2} | " + " | ".join(parts)
            docs.append(text)
    return docs


def build_index(texts: list[str], model: SentenceTransformer):
    if not texts:
        return None, None
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.asarray(embeddings, dtype=np.float32))
    return index, texts


def load_persisted(model: SentenceTransformer):
    if not STORE_PATH.exists():
        return None, []
    with open(STORE_PATH, "rb") as f:
        data = pickle.load(f)
    texts = data["texts"]
    idx, texts = build_index(texts, model)
    return idx, texts


def save_store(texts: list[str]):
    with open(STORE_PATH, "wb") as f:
        pickle.dump({"texts": texts}, f)


def retrieve(index, texts: list[str], model: SentenceTransformer, query: str, k: int = 12):
    q = model.encode([query], normalize_embeddings=True)
    scores, idxs = index.search(np.asarray(q, dtype=np.float32), min(k, len(texts)))
    out = []
    for rank, j in enumerate(idxs[0]):
        if j < 0 or j >= len(texts):
            continue
        out.append((float(scores[0][rank]), texts[j]))
    return out


def rerank(query: str, hits: list[tuple[float, str]], reranker: CrossEncoder, top_k: int = 6):
    if not hits:
        return []
    pairs = [[query, h[1]] for h in hits]
    scores = reranker.predict(pairs)
    order = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), hits[i][1]) for i in order]


@st.cache_resource
def get_embedder():
    return SentenceTransformer(EMBED_MODEL)


@st.cache_resource
def get_reranker():
    return CrossEncoder(RERANKER)


def _collect_corpus(use_sample: bool, uploaded) -> list[str]:
    all_texts: list[str] = []
    if use_sample and SAMPLE_DIR.exists():
        for path in sorted(list(SAMPLE_DIR.glob("*.xlsx")) + list(SAMPLE_DIR.glob("*.csv"))):
            all_texts.extend(_table_file_to_documents(path.read_bytes(), path.name))
    if uploaded:
        for f in uploaded:
            all_texts.extend(_table_file_to_documents(f.getvalue(), f.name))
    seen = set()
    uniq = []
    for t in all_texts:
        key = re.sub(r"\s+", " ", t[:500])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(t)
    return uniq


def main():
    configure_page("PartsAssist", icon="🔧")
    app_header(
        product="PartsAssist",
        title="Parts & service intelligence",
        subtitle="Search parts catalogs, repair procedures, and product safety notices.",
    )

    sidebar_brand("PartsAssist", "Import catalogs or ask a question below.")
    uploaded = st.sidebar.file_uploader("Import catalog (Excel / CSV)", type=["xlsx", "csv"], accept_multiple_files=True)
    use_live = st.sidebar.toggle("Include live repair guides & recalls", value=True)

    model_id = MODEL_CATALOG[DEFAULT_MODEL_KEY]
    retrieve_k, rerank_k = 14, 6
    use_sample = True
    with admin_panel():
        _, model_id = admin_model_picker("parts_model")
        use_sample = st.checkbox("Load bundled reference catalogs", value=True)
        retrieve_k = st.slider("Retrieval depth", 6, 24, 14)
        rerank_k = st.slider("Rerank top results", 2, 10, 6)
        if st.button("Rebuild search index", use_container_width=True):
            texts = _collect_corpus(use_sample, uploaded)
            idx, texts = build_index(texts, get_embedder())
            st.session_state.index = idx
            st.session_state.corpus = texts
            if texts:
                save_store(texts)
            st.success(f"Index updated — {len(texts)} documents.")
        if st.button("Restore saved index", use_container_width=True) and STORE_PATH.exists():
            idx, texts = load_persisted(get_embedder())
            st.session_state.index = idx
            st.session_state.corpus = texts
            st.success(f"Restored {len(texts)} documents.")

    model = get_embedder()
    reranker = get_reranker()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "index" not in st.session_state:
        st.session_state.index = None
    if "corpus" not in st.session_state:
        st.session_state.corpus = []

    if st.session_state.index is None and not st.session_state.corpus and use_sample:
        with loading("Preparing knowledge base…"):
            texts = _collect_corpus(use_sample, None)
            if texts:
                idx, texts = build_index(texts, model)
                st.session_state.index = idx
                st.session_state.corpus = texts

    if st.session_state.corpus:
        status_row([("Knowledge base", f"{len(st.session_state.corpus)} docs"), ("Status", "Ready")])

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_citations(m["sources"])

    prompt = st.chat_input("Ask about a part, symptom, or repair procedure…")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        sources_display: list[str] = []
        if st.session_state.index is None or not st.session_state.corpus:
            reply = "The knowledge base is empty. Import a catalog file or contact your administrator."
        else:
            hits = retrieve(st.session_state.index, st.session_state.corpus, model, prompt, k=retrieve_k)
            live_ctx: list[str] = []
            if use_live:
                with loading("Checking repair databases…"):
                    live_ctx.extend(fetch_ifixit_guides(prompt, limit=4))
                    live_ctx.extend(fetch_openfda_recalls(prompt, limit=3))
            ranked = rerank(prompt, hits, reranker, top_k=rerank_k)
            contexts = [h[1] for h in ranked] + live_ctx
            sources_display = [h[1][:280] for h in ranked] + [lc[:280] for lc in live_ctx]
            tokenizer, llm, device = get_llm(model_id)
            with loading("Generating answer…"):
                reply = rag_generate(
                    tokenizer, llm, device, SYSTEM_PROMPT, prompt, contexts, max_new_tokens=512
                )
        st.session_state.messages.append({"role": "assistant", "content": reply, "sources": sources_display})
        st.rerun()

    app_footer("PartsAssist")


if __name__ == "__main__":
    main()
