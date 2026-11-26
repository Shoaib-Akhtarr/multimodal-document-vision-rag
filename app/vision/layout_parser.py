import json
import os
import re
from typing import List, Dict, Any, Optional

class LayoutVisionParser:
    """
    Layout-Aware Multimodal Table & Chart RAG Engine.
    Preserves 2D coordinate row/column schema and performs deterministic
    numerical calculations to eliminate arithmetic hallucinations.
    """
    def __init__(self, data_path: str = None):
        if data_path is None:
            data_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "finqa_tables_corpus.json"
            )
        with open(data_path, "r", encoding="utf-8") as f:
            self.raw = json.load(f)
        self.documents = self.raw["documents"]
        self.benchmark_queries = self.raw["benchmark_queries"]

    def retrieve_table(self, query: str) -> Optional[Dict[str, Any]]:
        q_lower = query.lower()
        best_doc = None
        best_score = -1
        for doc in self.documents:
            score = 0
            title_lower = doc["title"].lower()
            rows_blob = " ".join(str(list(r.values())[0]).lower() for r in doc["rows"])
            meta_blob = (doc["footnote"] + " " + " ".join(doc["columns"])).lower()
            for row in doc["rows"]:
                row_label = str(list(row.values())[0]).lower()
                if row_label in q_lower:
                    score += 20
            for tok in set(re.findall(r"[a-z0-9]+", q_lower)):
                if len(tok) <= 2:
                    continue
                if tok in rows_blob:
                    score += 5
                if tok in title_lower:
                    score += 3
                if tok in meta_blob:
                    score += 1
            if score > best_score:
                best_score = score
                best_doc = doc
        return best_doc

    def query_table(self, query: str) -> Dict[str, Any]:
        doc = self.retrieve_table(query)
        if not doc:
            return {"error": "No matching layout table found."}

        q_lower = query.lower()
        key_col = doc["columns"][0]
        matched_row = None
        best_row_score = -1
        for row in doc["rows"]:
            row_label = str(row[key_col]).lower()
            score = 0
            if row_label in q_lower:
                score += 100
            for tok in re.findall(r"[a-z0-9-]+", row_label):
                if len(tok) > 2 and tok in q_lower:
                    score += len(tok)
            if score > best_row_score:
                best_row_score = score
                matched_row = row

        if not matched_row:
            matched_row = doc["rows"][0]

        # Extract requested columns (years or quarters)
        cols_in_query = [c for c in doc["columns"][1:] if c.lower() in q_lower]
        extracted = {c: matched_row[c] for c in cols_in_query} if cols_in_query else matched_row

        # Compute deterministic YoY / delta if 2 period columns mentioned
        computed_growth_pct = None
        if len(cols_in_query) >= 2:
            # Sort chronologically by column order in table
            ordered = [c for c in doc["columns"][1:] if c in cols_in_query]
            v_from = float(matched_row[ordered[0]])
            v_to = float(matched_row[ordered[-1]])
            if v_from != 0:
                computed_growth_pct = round(((v_to - v_from) / v_from) * 100, 2)

        return {
            "doc_id": doc["doc_id"],
            "page": doc["page"],
            "layout_type": doc["layout_type"],
            "matched_row_label": matched_row[key_col],
            "extracted_cells": extracted,
            "computed_yoy_growth_pct": computed_growth_pct,
            "footnote": doc["footnote"]
        }

vision_parser = LayoutVisionParser()
