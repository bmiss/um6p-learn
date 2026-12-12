"""Evaluation runner (guide section 15).

  python evaluation/run_eval.py retrieval [--k 5] [--hybrid]
  python evaluation/run_eval.py answers   [--mode Explain]
"""
import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from core.retriever import CourseRetriever  # noqa: E402

LABEL = re.compile(r"\[S(\d+)\]")


def load_items(path=HERE / "eval_set.jsonl"):
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def cited_labels(answer: str) -> set[int]:
    return {int(n) for n in LABEL.findall(answer)}


def invalid_citations(answer: str, n_passages: int) -> set[int]:
    return {n for n in cited_labels(answer) if not 1 <= n <= n_passages}


def retrieval_eval(retriever, items, k=5, hybrid=False):
    hits, rr, rows = 0, 0.0, []
    in_scope = [it for it in items if it["expected_sources"]]
    for it in items:
        results = retriever.search(it["question"], top_k=k, hybrid=hybrid)
        sources = [r["source"] for r in results]
        top = results[0]["score"] if results else 0.0
        rank = next((i + 1 for i, s in enumerate(sources)
                     if s in it["expected_sources"]), None)
        if it["expected_sources"]:
            hits += rank is not None
            rr += 1 / rank if rank else 0
        rows.append((it["id"], it["category"], rank, top, sources[:3]))
    print(f"{'id':6} {'category':26} {'rank':>4} {'top':>5}  top-3 sources")
    for r in rows:
        print(f"{r[0]:6} {r[1]:26} {str(r[2] or '-'):>4} {r[3]:5.2f}  "
              f"{', '.join(r[4])}")
    n = len(in_scope)
    print(f"\nhit@{k}: {hits}/{n} = {hits / n:.0%}   MRR: {rr / n:.3f}   "
          f"(hybrid={hybrid})")
    oos = [r[3] for r, it in zip(rows, items) if it["expect"] == "abstain"]
    ins = [r[3] for r, it in zip(rows, items) if it["expected_sources"]]
    if oos:
        print(f"Top similarity: in-scope min {min(ins):.2f} / mean "
              f"{sum(ins) / len(ins):.2f}; out-of-scope max {max(oos):.2f}. "
              "Use these to calibrate min_score.")
    return hits / n


def answers_eval(retriever, items, mode="Explain", k=5):
    from core.tutor import BusinessStatisticsTutor
    tutor = BusinessStatisticsTutor()
    if tutor.retrieval_only:
        from core.config import llm_setup_hint
        sys.exit(f"No language model configured: {llm_setup_hint()}.")
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"answers_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "category", "expect", "question", "answer",
                         "sources", "invalid_citations", "latency_s",
                         "rubric_correct", "rubric_citations",
                         "rubric_pedagogy", "reviewer_notes"])
        for it in items:
            passages = retriever.search(it["question"], top_k=k, hybrid=True)
            start = time.perf_counter()
            answer = tutor.answer(it["question"], passages, mode)
            latency = time.perf_counter() - start
            writer.writerow([
                it["id"], it["category"], it["expect"], it["question"],
                answer, "; ".join(f"S{i}={p['source']} p{p['page']}"
                                  for i, p in enumerate(passages, 1)),
                ",".join(map(str, sorted(invalid_citations(
                    answer, len(passages))))), f"{latency:.2f}",
                "", "", "", ""])
            print(f"{it['id']} done ({latency:.1f}s)")
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["retrieval", "answers"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--mode", default="Explain")
    args = parser.parse_args()
    retriever = CourseRetriever()
    items = load_items()
    if args.task == "retrieval":
        retrieval_eval(retriever, items, args.k, args.hybrid)
    else:
        answers_eval(retriever, items, args.mode, args.k)


if __name__ == "__main__":
    main()
