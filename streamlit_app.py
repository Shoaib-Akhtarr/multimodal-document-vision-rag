import os
import sys
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.vision.layout_parser import vision_parser
from app.evaluate import run_benchmark

st.set_page_config(page_title="Multimodal Document Vision RAG", page_icon="📊", layout="wide")
st.title("📊 Multimodal Document Vision RAG (FinQA)")
st.caption("Layout-Aware 2D Financial Table Parsing · Deterministic YoY Arithmetic")

with st.sidebar:
    st.header("FinQA Corpus")
    st.metric("Indexed Tables & Charts", len(vision_parser.documents))
    st.metric("Benchmark Queries", len(vision_parser.benchmark_queries))
    if st.button("Run FinQA Benchmark", use_container_width=True):
        report = run_benchmark()
        st.success("Benchmark Complete")
        st.metric("Exact Cell & Math Accuracy", f"{report['exact_cell_and_math_accuracy']}%")
        st.metric("Avg Latency", f"{report['avg_latency_ms']} ms")

presets = [q["query"] for q in vision_parser.benchmark_queries]
selected = st.selectbox("Select a FinQA Query:", ["Custom..."] + presets)
query = st.text_input("Financial table query:", value=presets[0] if selected == "Custom..." else selected)

if st.button("Extract Cells & Compute Metrics", type="primary"):
    res = vision_parser.query_table(query)
    if "error" in res:
        st.error(res["error"])
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Document ID", res["doc_id"])
        c2.metric("Page / Layout", f"p.{res['page']} ({res['layout_type']})")
        yoy = res.get("computed_yoy_growth_pct")
        c3.metric("Deterministic YoY Growth", f"{yoy}%" if yoy is not None else "N/A")

        st.subheader(f"Matched Row: {res['matched_row_label']}")
        st.json(res["extracted_cells"])
        st.caption(f"Footnote: {res['footnote']}")

        # Render full source table
        doc = next((d for d in vision_parser.documents if d["doc_id"] == res["doc_id"]), None)
        if doc:
            st.subheader(f"Source Table — {doc['title']}")
            df = pd.DataFrame(doc["rows"])
            st.dataframe(df, use_container_width=True)
            numeric_cols = [c for c in doc["columns"][1:] if c in df.columns]
            if numeric_cols:
                chart_df = df.set_index(doc["columns"][0])[numeric_cols]
                st.bar_chart(chart_df)
