"""Replay the first week of FreeInference sessions containing subagents."""

import argparse
import json
from collections import Counter
from urllib.request import urlopen

from core.cache_engine import CacheEngine, make_policy
from core.config import BLOCK_SIZE

BASE = ("https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/"
        "resolve/f65ece8f88f53e3d4e86766b565b8bc3f79344b1/"
        "release/2026-05-17_2026-05-23/traces/")


def sessions(holdout=False):
    try:
        from compression import zstd
    except ImportError:
        import zstandard as zstd

    base = BASE.replace("05-17_2026-05-23", "05-24_2026-05-30") if holdout else BASE
    for day in ([24] if holdout else range(17, 24)):
        with urlopen(f"{base}2026-05-{day}.jsonl.zst", timeout=60) as response:
            with zstd.open(response, "rt") as stream:
                for line in stream:
                    yield json.loads(line)


def requests(session):
    for request in session["requests"]:
        yield session["session_id"], request
        for call in request["tool_calls"]:
            if call["subagent"]:
                yield from requests(call["subagent"])


def replay(roots, capacities=(4096, 8192, 16384)):
    totals = Counter()
    hits = Counter()
    assert BLOCK_SIZE == 16
    for root in roots:
        rows = sorted(requests(root), key=lambda row: row[1]["start_ms"])
        if not any(agent != root["session_id"] for agent, _ in rows):
            continue

        totals["workflows"] += 1
        engines = {}
        for size in capacities:
            for policy in ("LRU", "AgentKV-Markov"):
                for partial in (False, True):
                    label = policy + ("+partial" if partial else "")
                    engines[size, label] = CacheEngine(size, make_policy(policy), partial_eviction=partial)
        for agent, row in rows:
            totals["requests"] += 1
            usage = row["provider_tokens"]
            if usage["cached"] is not None and usage["prompt"] is not None:
                totals["reported"] += 1
                totals["cached"] += usage["cached"]
                totals["prompt"] += usage["prompt"]

            # Repeat each opaque ID to preserve block boundaries and prefix equality.
            tokens = []
            for block in row["block_ids"]:
                tokens.extend([block] * BLOCK_SIZE)
            if tokens:
                # A different model or provider must diverge at the very first block.
                tokens[0] = (row["provider"], row["model"], tokens[0])
            totals["blocks"] += len(row["block_ids"])
            for engine in engines.values():
                engine.run_request(agent, tokens)

        for key, engine in engines.items():
            engine.check_invariants()
            hits[key] += engine.hit_blocks
    return totals, hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true", help="Replay May 24 instead of May 17–23")
    totals, hits = replay(sessions(parser.parse_args().holdout))
    print(dict(totals))
    if totals["prompt"]:
        print(f"Provider cached tokens (reported only): {totals['cached'] / totals['prompt']:.2%}")
    for (size, policy), count in hits.items():
        print(f"Replay {size:5} blocks  {policy:15} {count:,} hits  {count / totals['blocks']:.2%}")
