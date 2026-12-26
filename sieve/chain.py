"""Optional live adapter: read subnet state from a Bittensor endpoint into a
sieve.snapshot.v1 file.

Requires the Bittensor SDK (``pip install bittensor``); everything else in
Sieve is stdlib-only.  Read-only: this module never signs or submits anything.

The full-mainnet snapshot shipped in ``data/`` was collected with this same
layout (`bittensor 11.3.17`, endpoint wss://entrypoint-finney.opentensor.ai:443).
"""

from __future__ import annotations

import datetime
from typing import Dict, Iterable, List, Optional

HYP = ["Kappa", "BondsPenalty", "BondsMovingAverage", "ActivityCutoff", "MaxAllowedValidators",
       "MinAllowedWeights", "MaxWeightsLimit", "Yuma3On", "LiquidAlphaOn", "Rho"]


def _alpha(x) -> float:
    try:
        return float(x.alpha)
    except Exception:
        try:
            return float(x.rao) / 1e9
        except Exception:
            return 0.0


def _tao(x) -> float:
    try:
        return float(x.tao)
    except Exception:
        return 0.0


def _subnet_entry(sub, netuid: int) -> dict:
    mg = sub.subnets.metagraph(netuid, commitments=False)
    wm = dict(sub.query_map(("SubtensorModule", "Weights"), [netuid]))
    bm = dict(sub.query_map(("SubtensorModule", "Bonds"), [netuid]))
    hyper = {}
    for h in HYP:
        try:
            hyper[h] = sub.query(("SubtensorModule", h), [netuid])
        except Exception:
            hyper[h] = None
    owner_hot = getattr(mg, "owner_hotkey", None)
    owner_uid = None
    vals = []
    dests = {}
    for n in mg.neurons:
        uid = int(n.uid)
        row = [(int(d), int(w)) for d, w in wm.get(uid, [])]
        if owner_hot and n.hotkey == owner_hot:
            owner_uid = uid
        if n.validator_permit or row:
            vals.append({
                "uid": uid, "hotkey": str(n.hotkey),
                "stake_weight": round(_alpha(n.total_stake), 6),
                "alpha_stake": round(_alpha(n.alpha_stake), 6),
                "tao_stake": round(_tao(n.tao_stake), 6),
                "permit": bool(n.validator_permit), "active": bool(n.active),
                "last_update": int(n.last_update), "block_at_registration": int(n.block_at_registration),
                "chain_consensus": round(float(n.consensus), 6),
                "chain_incentive": round(float(n.incentive), 6),
                "chain_dividends": round(float(n.dividends), 6),
                "weights": row,
                "bonds": [(int(d), int(w)) for d, w in bm.get(uid, [])],
            })
        if (n.consensus or n.incentive or n.dividends) and not (n.validator_permit or row):
            dests[str(uid)] = {"consensus": round(float(n.consensus), 6),
                               "incentive": round(float(n.incentive), 6),
                               "dividends": round(float(n.dividends), 6)}
    return {
        "netuid": netuid, "tempo": int(mg.tempo),
        "n_neurons": len(mg.neurons), "block": int(mg.block), "owner_uid": owner_uid,
        "hyper": {k: (int(v) if isinstance(v, (bool, int)) else v) for k, v in hyper.items()},
        "validators": vals, "dest_chain": dests,
        "n_active": sum(1 for n in mg.neurons if n.active),
        "n_permit": sum(1 for n in mg.neurons if n.validator_permit),
    }


def collect_live_subnet(netuid: int = 1, network: str = "finney") -> dict:
    """Read one subnet into a sieve.snapshot.v1 dict."""
    import bittensor as bt
    sub = bt.Subtensor(network=network)
    block = int(sub.block)
    snap = {"schema": "sieve.snapshot.v1", "chain": network, "block": block,
            "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "subnets": {str(netuid): _subnet_entry(sub, netuid)}}
    try:
        snap["stake_threshold_rao"] = int(sub.query(("SubtensorModule", "StakeThreshold")))
    except Exception:
        pass
    return snap


def collect_live(networks: Optional[Iterable[int]] = None, network: str = "finney") -> dict:
    """Read several subnets (or all of them when `networks` is None)."""
    import bittensor as bt
    sub = bt.Subtensor(network=network)
    block = int(sub.block)
    snap = {"schema": "sieve.snapshot.v1", "chain": network, "block": block,
            "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "subnets": {}}
    if networks is None:
        networks = [int(s.netuid) for s in sub.subnets.all()]
    for nu in networks:
        snap["subnets"][str(nu)] = _subnet_entry(sub, int(nu))
    try:
        snap["stake_threshold_rao"] = int(sub.query(("SubtensorModule", "StakeThreshold")))
    except Exception:
        pass
    return snap
