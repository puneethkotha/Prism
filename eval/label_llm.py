"""Optional LLM judge (UMBRELA-style graded relevance) for the pool.

This is the alternative to the deterministic heuristic judge in label.py. It was
NOT run in the environment that produced the committed qrels (no Anthropic API
key was available); it is provided so the judgment set can be regenerated with an
LLM judge by anyone with a key:

    ANTHROPIC_API_KEY=... python eval/label_llm.py --model claude-3-5-haiku-latest

The prompt follows UMBRELA (Upadhyay et al., 2024): the model is asked to reason
about query intent and passage, then emit a single integer grade 0-3 with the
standard rubric. Output goes to eval/qrels.txt in TREC format, so run_all.py
consumes it unchanged. The scope caveat in agreement.md applies equally here.
"""
from __future__ import annotations

import os
import re
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from corpus import Corpus  # noqa: E402

HERE = Path(__file__).parent

UMBRELA_PROMPT = """You are a search-quality rater. Given a user QUERY and a product PASSAGE,
judge how well the product satisfies the query's intent. Use this 0-3 scale:

3 = Perfect: exactly the product type the user wants, with the key attributes.
2 = Relevant: the right product type and satisfies the core need.
1 = Marginal: same domain but wrong type, an accessory, or missing the key need.
0 = Irrelevant: a different product; does not satisfy the query.

Think step by step about (a) the product type the query asks for, (b) the
required attributes / constraints (including negations like "not X"), and (c)
whether this passage matches. Then output ONLY a line of the form:
GRADE: <0|1|2|3>

QUERY: {query}
PASSAGE: {passage}
"""


def grade_with_llm(client, model: str, query: str, passage: str) -> int:
    msg = client.messages.create(
        model=model,
        max_tokens=200,
        messages=[{"role": "user", "content": UMBRELA_PROMPT.format(query=query, passage=passage[:1500])}],
    )
    text = msg.content[0].text
    m = re.search(r"GRADE:\s*([0-3])", text)
    return int(m.group(1)) if m else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="claude-3-5-haiku-latest")
    args = parser.parse_args()

    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY not set. This path is optional; the "
                         "reproducible default judge is eval/label.py.")
    import anthropic
    client = anthropic.Anthropic(api_key=key)

    corpus = Corpus()
    pool = [json.loads(l) for l in (HERE / "pool.jsonl").read_text().splitlines() if l.strip()]

    lines = []
    for row in pool:
        for idx in row["doc_indices"]:
            doc = corpus.docs[idx]
            g = grade_with_llm(client, args.model, row["query"], doc["text"])
            lines.append(f"{row['qid']} 0 {doc['id']} {g}")
    (HERE / "qrels.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} LLM judgments to qrels.txt")


if __name__ == "__main__":
    main()
