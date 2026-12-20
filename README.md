# AgentKV

A simulator for the KV cache in an LLM server running multi-agent workflows. It asks a simple question. When several agents share a model and GPU memory fills up, which agent's prompt should the server keep?

[Try the four-agent simulator](https://sahil261005.github.io/AgentKV/#sim) · [Read the illustrated guide](EXPLANATION.pdf)

## The paper behind AgentKV

The starting point is **[KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows](https://arxiv.org/abs/2507.07400)** by Pan et al. (2025). Each agent tends to reuse the same instructions. KVFlow uses the workflow's execution graph to estimate when those instructions will be needed again. That estimate guides both eviction and prefetching from CPU memory.

AgentKV implements a simplified version of that idea in Python. It uses breadth-first search (BFS) for distance in the workflow graph, then compares it with a Markov chain that learns from the request sequence. Two other papers informed the storage layer:

| Paper | Idea used here |
|---|---|
| [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (Kwon et al., 2023) | Allocate KV memory in fixed-size blocks. The simulator tracks 16 tokens per block. |
| [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) (Zheng et al., 2024) | Store shared prompt prefixes in a radix tree so that two agents with identical opening tokens can reuse the same blocks. |

## One eviction decision

Suppose the agents run in a loop: **Planner → Retriever → Coder → Reviewer → Planner**. There is room for three agents' fixed prompts. When Reviewer arrives, least recently used (LRU) evicts Planner. One request later, Planner needs its prompt back.

**BFS eviction.** Starting at Reviewer, BFS visits each reachable agent in order of distance. Planner is one step away, Retriever two, and Coder three. The engine evicts Coder's prefix. It scores only unlocked leaves of the radix tree. If several agents share a prefix, the closest owner's distance counts. Age breaks ties.

**Markov prefetching.** A review can also send work back to Coder. BFS sees Planner and Coder one hop away, even when one branch occurs far more often. The Markov policy counts transitions as requests arrive and estimates the expected number of steps until each agent runs. The two-tier simulator uses that ranking to bring likely prefixes from CPU memory into GPU memory early.

**Partial eviction.** A radix-tree leaf can hold many blocks. If the engine needs ten free blocks and selects a 100-block leaf, it can split the leaf, free the last ten and keep the first ninety. This option works with either LRU or Markov.

[Cache engine](core/cache_engine.py) · [Eviction policies](core/eviction_policy.py) · [Two-tier engine](core/tiered_engine.py)

## Evaluation

### Controlled workflows

The [benchmark](benchmarks/run_eval.py) generates prompts with shared system instructions, a fixed prefix for each agent and a fresh task suffix. Each policy gets the same 200 requests and memory budget. The figures below are averages over ten random seeds, using Llama 3 8B KV-cache dimensions.

| Workload and GPU cache | Metric | Baseline | AgentKV |
|---|---|---:|---:|
| Four-agent loop, 720 MiB | Block hit rate | LRU: 13.12% | BFS: **64.93%** |
| Branching loop, 720 MiB | Tokens recomputed per trace | LRU: 249,139 | BFS: **93,082** |
| Branching loop, 600 MiB with a 2 GiB CPU tier | GPU block hit rate | BFS prefetch: 74.6% | Markov prefetch: **82.0%** |
| Same two-tier experiment | Modeled stall per request | BFS prefetch: 1.635 ms | Markov prefetch: **0.882 ms** |

The **4.95×** figure is 64.93 ÷ 13.12. BFS matched the hit rate of Bélády's future-aware reference policy on that loop. The **46%** stall reduction comes from fewer blocks copied on demand (19.49 to 10.51 per request). The timing model assumes 25 GB/s transfers and full overlap for prefetched copies. Hardware latency remains unmeasured. [Full benchmark tables](results/RESULTS.md) · [Raw capacity sweep](results/sweep.csv)

### Replay real agent traffic

The [replay script](benchmarks/real_trace.py) downloads a pinned revision of the [FreeInference Agentic Trace](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace) from Harvard MadSys (CC BY 4.0). It selects sessions with subagent requests, sorts the requests by start time and replays their anonymized prompt blocks. Each workflow starts with an empty cache. Across May 17–24, 2026, the sample contains **1,559 recorded requests and 7,321,788 block accesses** in 12 workflows.

| Sample | Cache capacity | LRU hit rate | Markov | LRU + partial eviction | Markov + partial eviction |
|---|---:|---:|---:|---:|---:|
| May 17–23 | 4,096 blocks | 66.39% | 66.39% | 66.58% | 66.58% |
| May 17–23 | 8,192 blocks | 94.02% | 94.02% | 94.04% | 94.04% |
| May 17–23 | 16,384 blocks | 96.98% | 96.98% | 96.98% | 96.98% |
| May 24 (held out) | 4,096 blocks | 71.89% | 71.89% | 71.98% | 71.98% |
| May 24 (held out) | 8,192 blocks | 93.61% | 93.60% | **93.75%** | 93.74% |
| May 24 (held out) | 16,384 blocks | 96.55% | 96.52% | 96.55% | 96.54% |

The first week had only 36 agent switches across 1,099 consecutive request pairs. LRU and Markov tied. On the 451 held-out requests at 8,192 blocks, ordinary LRU recorded 144,180 misses. Markov with partial eviction recorded 141,279, or **2,901 fewer block misses**. LRU with partial eviction did slightly better still (141,050 misses). Keeping the reusable part of a leaf accounted for the gain on this sample.

## Run it locally

From the repository root, with Python 3.10 or later:

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 -m benchmarks.run_eval
```

The synthetic run writes its report, JSON summaries and CSV to `results/`. Tests include comparisons against a brute-force prefix cache, checks for leaked blocks and tests that active requests keep their prefixes.

For the public traces, install `zstandard` if using Python below 3.14, then run:

```bash
python3 -m benchmarks.real_trace
python3 -m benchmarks.real_trace --holdout
```

For the FastAPI interface, run `python3 -m uvicorn api.main:app` and open `http://127.0.0.1:8000/docs`. The [browser visualizer](https://sahil261005.github.io/AgentKV/) replays steps recorded from the engine and can also be opened locally from [docs/index.html](docs/index.html).
