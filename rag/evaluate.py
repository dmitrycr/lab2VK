"""Measure the three ranking modes on the same labeled queries."""

import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from rag.backends import request_json

LABELS = Path("data/eval/questions.json")
API = "http://127.0.0.1:8080"
K = 5


def metrics(results: list[dict], relevant: set[str]) -> dict:
    locations = [item["location"] for item in results]
    first_rank = next((rank for rank, loc in enumerate(locations, 1) if loc in relevant), None)
    return {
        "hit_at_1": int(first_rank == 1),
        f"recall_at_{K}": len(relevant.intersection(locations)) / len(relevant),
        f"mrr_at_{K}": 1 / first_rank if first_rank else 0,
        "first_relevant_rank": first_rank,
        "top_1": locations[0] if locations else None,
    }


def main():
    queries = json.loads(LABELS.read_text(encoding="utf-8"))
    rows = []
    for record in queries:
        row = {"id": record["id"], "expected": record["relevant"]}
        for mode in ("dense", "bm25", "hybrid"):
            start = perf_counter()
            response = request_json("API", "POST", f"{API}/search", {
                "question": record["question"], "mode": mode, "k": K,
            }, timeout=180)
            row[mode] = metrics(response["results"], set(record["relevant"]))
            row[mode]["ms"] = round((perf_counter() - start) * 1000, 1)
        rows.append(row)

    summary = {}
    for mode in ("dense", "bm25", "hybrid"):
        keys = ("hit_at_1", f"recall_at_{K}", f"mrr_at_{K}")
        summary[mode] = {key: round(mean(row[mode][key] for row in rows), 4) for key in keys}
        summary[mode]["p50_ms"] = median(row[mode]["ms"] for row in rows)
    print(json.dumps({"queries": len(rows), "metrics": summary, "details": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
