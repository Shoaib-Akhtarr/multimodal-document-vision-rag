# 📑 Multimodal Document & Table Vision RAG (FinQA)

Layout-aware table and chart retrieval engine built over **FinQA** financial balance sheets and GAAP/Non-GAAP reconciliation reports. Eliminates arithmetic hallucinations via deterministic cell extraction.

## Run Tests & Benchmark
```bash
pytest -v tests/
python -m app.evaluate
```
