"""Streamlit UI for the RAG project.

Run with:
    streamlit run streamlit_app/app.py

Assumes the FastAPI backend is already running separately (see README) at
API_BASE_URL (default http://localhost:8000).
"""
import os
from typing import List

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Learning Project", layout="wide")
st.title("📚 RAG Learning Project")
st.caption(
    "FastAPI + ChromaDB + SentenceTransformers + Gemini. "
    "Built for learning purposes - not production hardened."
)


def _get_sources() -> List[str]:
    try:
        resp = requests.get(f"{API_BASE_URL}/sources", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.warning(f"Could not reach the API at {API_BASE_URL}: {exc}")
        return []


tab_ask, tab_contradict, tab_ingest = st.tabs(
    ["Ask a question", "Compare documents", "Ingest PDFs"]
)

with tab_ask:
    st.subheader("Ask a question across all ingested documents")
    sources = _get_sources()
    source_filter = st.selectbox(
        "Restrict to a single document (optional)", options=["(all documents)"] + sources
    )
    question = st.text_area("Your question (any language)", height=100)
    top_k = st.slider("Number of chunks to retrieve", min_value=1, max_value=20, value=5)

    if st.button("Ask", type="primary", disabled=not question.strip()):
        payload = {
            "question": question,
            "top_k": top_k,
            "source_filter": None if source_filter == "(all documents)" else source_filter,
        }
        with st.spinner("Retrieving context and generating answer..."):
            data = None
            try:
                resp = requests.post(f"{API_BASE_URL}/ask", json=payload, timeout=60)
                resp.raise_for_status()
                data = resp.json()
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")

        if data:
            if data["is_supported"]:
                st.success(data["answer"])
            else:
                st.info(data["answer"])

            if data["citations"]:
                st.markdown("### Citations")
                for c in data["citations"]:
                    with st.expander(f"{c['source']} — page {c['page']} (score {c['score']})"):
                        st.write(c["snippet"])
                        st.caption(f"chunk_id: {c['chunk_id']}")

with tab_contradict:
    st.subheader("Compare how two documents treat a topic")
    sources = _get_sources()
    if len(sources) < 2:
        st.warning("Ingest at least two documents to use this feature.")
    else:
        col1, col2 = st.columns(2)
        doc1 = col1.selectbox("Document 1", options=sources, key="doc1")
        doc2 = col2.selectbox(
            "Document 2", options=sources, index=min(1, len(sources) - 1), key="doc2"
        )
        topic = st.text_input("Topic to compare")

        if st.button("Compare", type="primary", disabled=not topic.strip() or doc1 == doc2):
            payload = {"doc1": doc1, "doc2": doc2, "topic": topic}
            with st.spinner("Retrieving passages and analyzing..."):
                data = None
                try:
                    resp = requests.post(f"{API_BASE_URL}/contradict", json=payload, timeout=60)
                    resp.raise_for_status()
                    data = resp.json()
                except requests.RequestException as exc:
                    st.error(f"Request failed: {exc}")

            if data:
                verdict_labels = {
                    "contradiction": "⚠️ Contradiction found",
                    "agreement": "✅ Documents agree",
                    "insufficient_information": "❓ Not enough information",
                    "unrelated": "↔️ Content not directly comparable",
                }
                st.markdown(f"### {verdict_labels.get(data['verdict'], data['verdict'])}")
                st.write(data["explanation"])

                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(f"**{doc1} passages**")
                    for c in data["doc1_citations"]:
                        with st.expander(f"page {c['page']}"):
                            st.write(c["snippet"])
                with col_b:
                    st.markdown(f"**{doc2} passages**")
                    for c in data["doc2_citations"]:
                        with st.expander(f"page {c['page']}"):
                            st.write(c["snippet"])

with tab_ingest:
    st.subheader("Ingest PDFs from the server-side data directory")
    st.caption(
        "This calls the /ingest endpoint, which reads PDFs already placed on "
        "the machine running the API (see README). It does not upload files "
        "from your browser - for that, you'd extend /ingest to accept file "
        "uploads (see README 'Future improvements')."
    )
    directory = st.text_input("Server-side directory", value="./data/pdfs")
    if st.button("Ingest now"):
        with st.spinner("Ingesting... this can take a while for many/large PDFs."):
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/ingest", params={"directory": directory}, timeout=600
                )
                resp.raise_for_status()
                data = resp.json()
                st.success(
                    f"Ingested {len(data['files_processed'])} file(s), "
                    f"{data['total_chunks']} chunks total."
                )
                st.json(data)
            except requests.RequestException as exc:
                st.error(f"Ingestion failed: {exc}")
