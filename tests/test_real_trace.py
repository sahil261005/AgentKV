from benchmarks.real_trace import replay


def request(start, blocks, cached=None, model="m"):
    return dict(start_ms=start, block_ids=blocks, model=model, provider="p",
                provider_tokens=dict(prompt=32, cached=cached), tool_calls=[])


def test_nested_replay():
    first = request(1, [1, 2], 0)
    child = dict(session_id="child", requests=[request(3, [1, 3], 16)])
    first["tool_calls"].append(dict(subagent=child))
    root = dict(session_id="parent", requests=[
        first, request(2, [1, 3]), request(4, [1, 3], model="other")
    ])
    solo = dict(session_id="solo", requests=[request(5, [1, 2])])

    totals, hits = replay([root, solo, root], capacities=[8])
    assert totals == dict(workflows=2, requests=8, blocks=16, reported=4, cached=32, prompt=128)
    # Each cold run reuses one block at t=2 and two at t=3.
    assert len(hits) == 4
    assert set(hits.values()) == {6}


def test_partial_eviction_preserves_parent_prefix():
    first = request(1, [1, 2, 3, 4])
    child = dict(session_id="child", requests=[request(2, [5])])
    first["tool_calls"].append(dict(subagent=child))
    root = dict(session_id="parent", requests=[first, request(3, [1, 2, 3, 4])])
    _, hits = replay([root], capacities=[4])
    for policy in ("LRU", "AgentKV-Markov"):
        assert hits[4, policy] == 0
        assert hits[4, policy + "+partial"] == 3
