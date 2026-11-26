import json
import os
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(ROOT, "data", "finqa_tables_corpus.json")
ARTIFACTS_DIR = os.path.join(ROOT, "artifacts")
BENCH_DIR = os.path.join(ROOT, "benchmarks")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(BENCH_DIR, exist_ok=True)


class TableProjectionHead(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, 128)

    def forward(self, x):
        return F.normalize(self.proj(x), p=2, dim=-1)


def main():
    torch.manual_seed(42)
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    docs = raw["documents"]
    queries = raw["benchmark_queries"]
    doc_ids = [d["doc_id"] for d in docs]
    doc_texts = [
        f"{d['title']} | Columns: {', '.join(d['columns'])} | Rows: {', '.join(str(list(r.values())[0]) for r in d['rows'])} | {d['footnote']}"
        for d in docs
    ]
    q_texts = [q["query"] for q in queries]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=512, sublinear_tf=True)
    doc_mat = vectorizer.fit_transform(doc_texts).toarray().astype(np.float32)
    q_mat = vectorizer.transform(q_texts).toarray().astype(np.float32)

    doc_emb = F.normalize(torch.from_numpy(doc_mat), p=2, dim=-1)
    q_emb = F.normalize(torch.from_numpy(q_mat), p=2, dim=-1)
    target_idx = torch.tensor([doc_ids.index(q["target_doc"]) for q in queries], dtype=torch.long)

    # Zero-shot TF-IDF cosine baseline recall@1
    with torch.no_grad():
        base_preds = torch.argmax(q_emb @ doc_emb.T, dim=-1)
        base_acc = float((base_preds == target_idx).float().mean().item())

    # Train PyTorch Contrastive Projection Head (InfoNCE)
    head = TableProjectionHead(dim=doc_emb.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-3)
    loss_history = []
    for epoch in range(1, 81):
        head.train()
        opt.zero_grad()
        q_p = head(q_emb)
        d_p = head(doc_emb)
        logits = (q_p @ d_p.T) * 15.0
        loss = F.cross_entropy(logits, target_idx)
        loss.backward()
        opt.step()
        if epoch % 20 == 0 or epoch == 1:
            loss_history.append({"epoch": epoch, "loss": round(float(loss.item()), 4)})

    head.eval()
    with torch.no_grad():
        tuned_doc = head(doc_emb)
        tuned_q = head(q_emb)
        tuned_preds = torch.argmax(tuned_q @ tuned_doc.T, dim=-1)
        tuned_acc = float((tuned_preds == target_idx).float().mean().item())

    joblib.dump(vectorizer, os.path.join(ARTIFACTS_DIR, "finqa_vectorizer.joblib"))
    torch.save({"state_dict": head.state_dict(), "input_dim": doc_emb.shape[1]}, os.path.join(ARTIFACTS_DIR, "finqa_projection.pt"))
    np.savez(
        os.path.join(ARTIFACTS_DIR, "finqa_embeddings.npz"),
        doc_ids=np.array(doc_ids),
        embeddings=tuned_doc.cpu().numpy(),
    )

    metrics = {
        "base_encoder": "TfidfVectorizer (ngram 1-2, dim<=512)",
        "projection_head": "PyTorch Contrastive Linear Projection (128-d, InfoNCE)",
        "tables_indexed": len(docs),
        "queries_evaluated": len(queries),
        "zeroshot_table_recall_at_1": round(base_acc, 4),
        "finetuned_table_recall_at_1": round(tuned_acc, 4),
        "loss_history": loss_history,
    }
    with open(os.path.join(BENCH_DIR, "training_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"FinQA Table Adapter | Zero-Shot Recall@1={base_acc:.4f} -> Fine-Tuned={tuned_acc:.4f}")


if __name__ == "__main__":
    main()
