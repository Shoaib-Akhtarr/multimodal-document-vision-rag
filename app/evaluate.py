import time
from app.vision.layout_parser import vision_parser

def run_benchmark():
    queries = vision_parser.benchmark_queries
    exact_matches = 0
    latencies = []

    for q in queries:
        start = time.perf_counter()
        res = vision_parser.query_table(q["query"])
        latencies.append((time.perf_counter() - start) * 1000)

        col_to = q["col_to"]
        val_ok = res["extracted_cells"].get(col_to) == q["expected_value"]
        growth_ok = True
        if "expected_yoy_pct" in q:
            growth_ok = res["computed_yoy_growth_pct"] == q["expected_yoy_pct"]

        if val_ok and growth_ok:
            exact_matches += 1

    return {
        "total_finqa_queries": len(queries),
        "exact_cell_and_math_accuracy": round((exact_matches / len(queries)) * 100, 1),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2)
    }

if __name__ == "__main__":
    print("=== MULTIMODAL VISION & TABLE RAG (FinQA) BENCHMARK ===")
    for k, v in run_benchmark().items():
        print(f"  {k}: {v}")
