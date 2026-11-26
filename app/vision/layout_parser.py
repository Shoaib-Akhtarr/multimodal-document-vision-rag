import json
import os
import re
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _InferenceProjectionHead(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, 128)

    def forward(self, x):
        return F.normalize(self.proj(x), p=2, dim=-1)


class LayoutVisionParser:
    """
    Layout-Aware Multimodal Table & Chart RAG Engine.
    Fuses trained PyTorch Contrastive Table Projection embeddings (finqa_projection.pt)
    with 2D schema row/column alignment for deterministic YoY math.
    """

    def __init__(self, data_path: str = None):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if data_path is None:
            data_path = os.path.join(root, "data", "finqa_tables_corpus.json")
        with open(data_path, "r", encoding="utf-8") as f:
            self.raw = json.load(f)
        self.documents = self.raw["documents"]
        self.benchmark_queries = self.raw["benchmark_queries"]

        artifacts = os.path.join(root, "artifacts")
        vec_p = os.path.join(artifacts, "finqa_vectorizer.joblib")
        ckpt_p = os.path.join(artifacts, "finqa_projection.pt")
        emb_p = os.path.join(artifacts, "finqa_embeddings.npz")
        self.vectorizer = joblib.load(vec_p) if os.path.exists(vec_p) else None
        self.proj_head = None
        self.doc_emb_map: Dict[str, np.ndarray] = {}
        if os.path.exists(ckpt_p) and os.path.exists(emb_p) and self.vectorizer is not None:
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            self.proj_head = _InferenceProjectionHead(dim=ckpt["input_dim"])
            self.proj_head.load_state_dict(ckpt["state_dict"])
            self.proj_head.eval()
            npz = np.load(emb_p)
            self.doc_emb_map = {str(did): vec for did, vec in zip(npz["doc_ids"], npz["embeddings"])}

    def _neural_table_scores(self, query: str) -> Dict[str, float]:
        if self.proj_head is None or self.vectorizer is None:
            return {}
        mat = self.vectorizer.transform([query]).toarray().astype(np.float32)
        q_t = F.normalize(torch.from_numpy(mat), p=2, dim=-1)
        with torch.no_grad():
            q_proj = self.proj_head(q_t)[0].numpy()
        return {did: float(np.dot(q_proj, emb)) for did, emb in self.doc_emb_map.items()}

    def retrieve_table(self, query: str) -> Optional[Dict[str, Any]]:
        q_lower = query.lower()
        neural_scores = self._neural_table_scores(query)
        best_doc = None
        best_score = -1.0
        for doc in self.documents:
            score = neural_scores.get(doc["doc_id"], 0.0) * 10.0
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

        cols_in_query = [c for c in doc["columns"][1:] if c.lower() in q_lower]
        extracted = {c: matched_row[c] for c in cols_in_query} if cols_in_query else matched_row

        computed_growth_pct = None
        if len(cols_in_query) >= 2:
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
            "footnote": doc["footnote"],
            "neural_projection_active": self.proj_head is not None,
        }


vision_parser = LayoutVisionParser()
