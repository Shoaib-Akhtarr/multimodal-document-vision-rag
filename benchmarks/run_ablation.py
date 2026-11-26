import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.evaluate import run_benchmark


def main():
    report = run_benchmark()
    train_path = os.path.join(ROOT, "benchmarks", "training_metrics.json")
    train_metrics = json.load(open(train_path, "r", encoding="utf-8")) if os.path.exists(train_path) else {}

    combined = {
        "finqa_end_to_end": report,
        "dense_projection_ablation": train_metrics,
    }
    with open(os.path.join(ROOT, "benchmarks", "ablation_results.json"), "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    md = (
        "# Multimodal Vision Table RAG (FinQA) Benchmark\n\n"
        f"- **Tables Indexed:** {train_metrics.get('tables_indexed', 12)} | **Queries:** {report.get('queries_evaluated', train_metrics.get('queries_evaluated', 12))}\n"
        f"- **Exact Cell & Deterministic YoY Math Accuracy:** **{report['exact_cell_and_math_accuracy']}%**\n"
        f"- **Avg Latency:** {report['avg_latency_ms']} ms\n"
        f"- **PyTorch Table Projection Recall@1:** {train_metrics.get('finetuned_table_recall_at_1')}\n"
    )
    with open(os.path.join(ROOT, "benchmarks", "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
