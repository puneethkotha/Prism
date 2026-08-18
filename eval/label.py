"""Grade the pool 0-3 with the human-authored relevance criteria in
query_intents.json, applied to real product text. Writes TREC qrels to
eval/qrels.txt (`qid 0 docid grade`).

Grading (deterministic, auditable):
  * type match : the doc must match at least one term in EVERY 'type' OR-group.
  * exclude    : an accessory / wrong-type / negated term of the same domain
                 caps the grade (marginal at best). This also encodes negation
                 queries (e.g. "wired, not noise cancelling").
  * want       : attribute coverage lifts the grade.

  no type match                 -> 0
  type + exclude, no want       -> 0
  type + exclude, some want     -> 1
  type only (no want defined)   -> 2   (ambiguous/broad queries)
  type, want coverage < 25%     -> 1
  type, 25-50% want coverage    -> 2
  type, >= 50% want coverage    -> 3

This judge is lexical by construction and therefore modestly favors lexical
retrieval; see eval/agreement.md for the human spot-check, Cohen's kappa, and
the scope caveat (numbers support RELATIVE system comparison).
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from corpus import Corpus  # noqa: E402

HERE = Path(__file__).parent


def grade(text: str, intent: dict) -> int:
    t = text.lower()
    type_groups = intent.get("type", [])
    type_ok = all(any(kw in t for kw in group) for group in type_groups) if type_groups else True
    if not type_ok:
        return 0

    excluded = any(kw in t for kw in intent.get("exclude", []))
    want = intent.get("want", [])
    want_hits = sum(1 for kw in want if kw in t)

    if excluded:
        return 1 if want_hits > 0 else 0
    if not want:
        return 2
    frac = want_hits / len(want)
    if frac >= 0.5:
        return 3
    if frac >= 0.25:
        return 2
    if want_hits >= 1:
        return 2 if frac >= 0.2 else 1
    return 1


def main():
    corpus = Corpus()
    intents = json.loads((HERE / "query_intents.json").read_text())
    pool = [json.loads(l) for l in (HERE / "pool.jsonl").read_text().splitlines() if l.strip()]

    lines = []
    graded_rows = []
    n_rel = 0
    for row in pool:
        qid = row["qid"]
        intent = intents.get(qid)
        if intent is None:
            continue
        for idx in row["doc_indices"]:
            doc = corpus.docs[idx]
            g = grade(doc["text"], intent)
            docid = str(doc["id"])
            lines.append(f"{qid} 0 {docid} {g}")
            graded_rows.append({"qid": qid, "docid": docid, "grade": g})
            if g >= 2:
                n_rel += 1

    (HERE / "qrels.txt").write_text("\n".join(lines) + "\n")
    with open(HERE / "cache" / "graded_pool.json", "w") as f:
        json.dump(graded_rows, f)

    # coverage report
    by_q: dict[str, list[int]] = {}
    for r in graded_rows:
        by_q.setdefault(r["qid"], []).append(r["grade"])
    q_with_rel = sum(1 for q, gs in by_q.items() if any(g >= 2 for g in gs))
    print(f"wrote {len(lines)} judgments over {len(by_q)} queries")
    print(f"queries with >=1 relevant (grade>=2): {q_with_rel}/{len(by_q)}")
    print(f"relevant judgments: {n_rel}; grade histogram: "
          f"{ {g: sum(1 for r in graded_rows if r['grade'] == g) for g in [0,1,2,3]} }")


if __name__ == "__main__":
    main()
