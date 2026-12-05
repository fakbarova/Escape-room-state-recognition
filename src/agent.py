"""Rule-based agent that turns perceived object states into actions.

The perception model (CLIP baseline or trained ResNet) is the only thing that
changes between experiments; the decision rules below are fixed.
"""
import random

import numpy as np

ACTIONS = {
    ("door", "closed"): "open_door",
    ("door", "open"): "go_through_door",
    ("container", "closed"): "open_container",
    ("container", "open"): "search_container",
    ("coffin_lid", "closed"): "open_coffin",
    ("coffin_lid", "open"): "search_coffin",
    ("flashlight", "closed"): "turn_on_flashlight",   # closed == off
    ("flashlight", "open"): "keep_flashlight_on",     # open == on
}


def decide(object_class, state):
    return ACTIONS[(object_class, state)]


def simulate_routes(records, preds, id_to_state, k=5, n_routes=2000, seed=0):
    """Task-level proxy metric.

    A 'route' is k randomly sampled test observations (e.g. k doors/containers
    the player meets). The route succeeds only if the agent picks the correct
    action for ALL k observations, using the perceived state. This is computed
    from real per-frame predictions; it is NOT a live in-game run.
    """
    rng = random.Random(seed)
    idx = list(range(len(records)))
    ok = []
    for _ in range(n_routes):
        route = rng.sample(idx, k) if len(idx) >= k else idx
        good = all(
            decide(records[i]["object_class"], id_to_state[int(preds[i])])
            == decide(records[i]["object_class"], id_to_state[records[i]["label"]])
            for i in route
        )
        ok.append(good)
    ok = np.array(ok, dtype=float)
    return {"k": k, "n_routes": n_routes, "route_success": float(ok.mean())}
