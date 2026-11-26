# 📑 Multimodal Financial Table RAG (FinQA Prototype)

Layout-aware table retrieval and deterministic YoY arithmetic engine over 12 structured financial statements (`data/finqa_tables_corpus.json`).

- **PyTorch Contrastive Table Projection (`artifacts/finqa_projection.pt`):** Loaded in `LayoutVisionParser.retrieve_table()` to compute dense table similarity alongside 2D row/column schema alignment.
- **Deterministic Math Engine:** Computes exact YoY deltas from aligned numeric table cells to prevent arithmetic hallucination.

> *Part of the research prototypes alongside [`corrective-rag-agent`](https://github.com/Shoaib-Akhtarr/corrective-rag-agent) and [`rag-evaluation-benchmark-harness`](https://github.com/Shoaib-Akhtarr/rag-evaluation-benchmark-harness).*

```bash
python training/train_table_retriever.py
python benchmarks/run_ablation.py
pytest -v tests/
```
