"""Weight-graph integrity audit for a Bittensor subnet snapshot.

Everything in this module is a *measurement on public chain state* (the
snapshot JSON produced by `sieve.chain` / `python -m sieve live`), not an
accusation: identical weight vectors can be benign convergence on obvious
winners, so every finding is phrased as "for review".
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .yuma import (EpochOutcome, YumaParams, dividends_from_stored_bonds,
                   masked_weights, sparse_to_dense, total_variation, yuma_epoch)

# --------------------------------------------------------------------------- #
# snapshot loading
# --------------------------------------------------------------------------- #

def load_snapshot(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    if snap.get("schema") != "sieve.snapshot.v1":
        raise ValueError("not a sieve.snapshot.v1 file: %s" % path)
    return snap


def iter_subnets(snap: dict):
    for k in sorted(snap["subnets"], key=lambda x: int(x)):
        yield snap["subnets"][k]


# --------------------------------------------------------------------------- #
# subnet vector helpers
# --------------------------------------------------------------------------- #

def subnet_vectors(sub: dict):
    """(n, stake, permit, active, weights_dense, bonds_dense, owner_uid)."""
    n = int(sub["n_neurons"])
    stake = [0.0] * n
    permit = [False] * n
    active = [False] * n
    wrows = {}
    brows = {}
    for v in sub["validators"]:
        uid = int(v["uid"])
        stake[uid] = float(v.get("stake_weight") or 0.0)
        permit[uid] = bool(v.get("permit"))
        active[uid] = bool(v.get("active"))
        if v.get("weights"):
            wrows[uid] = v["weights"]
        if v.get("bonds"):
            brows[uid] = v["bonds"]
    W = [[0.0] * n for _ in range(n)]
    for i, row in wrows.items():
        for d, w in row:
            d = int(d)
            if 0 <= d < n:
                W[i][d] = float(w)
    B = [[0.0] * n for _ in range(n)]
    for i, row in brows.items():
        for d, w in row:
            d = int(d)
            if 0 <= d < n:
                B[i][d] = float(w)
    return n, stake, permit, active, W, B, sub.get("owner_uid")


def chain_values(sub: dict) -> Dict[int, dict]:
    """uid -> {consensus, incentive, dividends} as reported by the metagraph."""
    out: Dict[int, dict] = {}
    for v in sub["validators"]:
        uid = int(v["uid"])
        out[uid] = dict(consensus=float(v.get("chain_consensus") or 0.0),
                        incentive=float(v.get("chain_incentive") or 0.0),
                        dividends=float(v.get("chain_dividends") or 0.0))
    for k, d in (sub.get("dest_chain") or {}).items():
        uid = int(k)
        cur = out.get(uid, dict(consensus=0.0, incentive=0.0, dividends=0.0))
        cur = dict(consensus=max(cur["consensus"], float(d.get("consensus") or 0.0)),
                   incentive=max(cur["incentive"], float(d.get("incentive") or 0.0)),
                   dividends=max(cur["dividends"], float(d.get("dividends") or 0.0)))
        out[uid] = cur
    return out


def replay_subnet(sub: dict, bonds_prev=None) -> Tuple[EpochOutcome, YumaParams]:
    n, stake, permit, active, W, B, owner = subnet_vectors(sub)
    params = YumaParams.from_hyper(sub.get("hyper"))
    out = yuma_epoch(stake, W, permit, active, owner_uid=owner, params=params, bonds_prev=bonds_prev)
    return out, params


# --------------------------------------------------------------------------- #
# 1) replay validation against chain state
# --------------------------------------------------------------------------- #

def validate_replay(sub: dict) -> dict:
    """Replay the last epoch from stored weights/stakes/bonds and diff against
    the metagraph's consensus, incentive and dividends."""
    out, _ = replay_subnet(sub, bonds_prev=None)
    _, _, _, _, _, B, _ = subnet_vectors(sub)
    div = dividends_from_stored_bonds(B, out.incentive)
    cv = chain_values(sub)

    d_cons = d_inc = d_div = 0.0
    for uid, ch in cv.items():
        if uid >= len(out.consensus):
            continue
        d_cons = max(d_cons, abs(out.consensus[uid] - ch["consensus"]))
        d_inc = max(d_inc, abs(out.incentive[uid] - ch["incentive"]))
        d_div = max(d_div, abs(div[uid] - ch["dividends"]))
    n_nonzero = sum(1 for c in cv.values() if c["consensus"] > 0 or c["incentive"] > 0 or c["dividends"] > 0)
    return dict(n_neurons=len(out.consensus), n_chain_nonzero=n_nonzero,
                max_abs_consensus=round(d_cons, 6), max_abs_incentive=round(d_inc, 6),
                max_abs_dividends=round(d_div, 6))


# --------------------------------------------------------------------------- #
# 2) weight-vector similarity / clone detection
# --------------------------------------------------------------------------- #

def _vec(row) -> Dict[int, float]:
    d: Dict[int, float] = {}
    for dest, w in row:
        w = float(w)
        if w > 0.0:
            d[int(dest)] = d.get(int(dest), 0.0) + w
    return d


def cosine(a: Dict[int, float], b: Dict[int, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def same_weight_vector(a: Dict[int, float], b: Dict[int, float], tol: float = 0.005) -> bool:
    """Same destination set and identical weight *ratios* (tolerance is relative
    to each vector's maximum weight, i.e. tolerance in u16/65535 units when tol=0.005)."""
    if not a or set(a) != set(b):
        return False
    ma, mb = max(a.values()), max(b.values())
    if ma <= 0.0 or mb <= 0.0:
        return False
    return all(abs(a[k] / ma - b[k] / mb) <= tol for k in a)


def subset_copy(small: Dict[int, float], big: Dict[int, float], tol: float = 0.02) -> bool:
    """`small` uses a subset of `big`'s destinations with the same relative weights."""
    if not small or len(small) >= len(big):
        return False
    if not set(small) <= set(big):
        return False
    ms, mb = max(small.values()), max(big.values())
    return all(abs(small[k] / ms - big[k] / mb) <= tol for k in small)


class _DSU:
    def __init__(self, items):
        self.p = {x: x for x in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def clone_clusters(voting: List[dict], stake: dict, voting_stake: float) -> dict:
    """Find clusters of validators whose normalised weight vectors are clones.

    voting: list of {"uid", "weights" (raw list), ...} for permitted validators with weights
    Returns {"clusters": [...], "trivial_single_dest": [...], "n_pairs": int}
    """
    vecs = {int(v["uid"]): _vec(v["weights"]) for v in voting}
    uids = [u for u in vecs if vecs[u]]
    dsu = _DSU(uids)
    n_pairs = 0
    pair_kind = {}
    for i in range(len(uids)):
        a = uids[i]
        for j in range(i + 1, len(uids)):
            b = uids[j]
            va, vb = vecs[a], vecs[b]
            nd = min(len(va), len(vb))
            if nd < 2:
                if nd == 1 and set(va) == set(vb) and same_weight_vector(va, vb):
                    pair_kind[(min(a, b), max(a, b))] = "single-destination"
                    dsu.union(a, b)
                continue
            if same_weight_vector(va, vb):
                dsu.union(a, b); n_pairs += 1
                pair_kind[(min(a, b), max(a, b))] = "identical"
            elif cosine(va, vb) >= 0.9995:
                dsu.union(a, b); n_pairs += 1
                pair_kind[(min(a, b), max(a, b))] = "near-identical"
    groups = defaultdict(list)
    for u in uids:
        groups[dsu.find(u)].append(u)

    clusters = []
    trivial = []
    for _, members in groups.items():
        if len(members) < 2:
            continue
        if all(len(vecs[m]) == 1 for m in members):
            trivial.append(sorted(members))
            continue
        members = sorted(members, key=lambda u: -stake.get(u, 0.0))
        leader = members[0]
        followers = members[1:]
        # are all followers exact (same_weight_vector) with the leader?
        exact = all(same_weight_vector(vecs[f], vecs[leader]) for f in followers)
        max_cos = min(cosine(vecs[f], vecs[leader]) for f in followers)
        clusters.append(dict(
            leader=leader, followers=followers, size=len(members),
            member_stakes=[round(stake.get(u, 0.0) / voting_stake, 6) if voting_stake else 0.0 for u in members],
            follower_stake_share=round(sum(stake.get(u, 0.0) for u in followers) / voting_stake, 6) if voting_stake else 0.0,
            cluster_stake_share=round(sum(stake.get(u, 0.0) for u in members) / voting_stake, 6) if voting_stake else 0.0,
            exact=exact, min_cosine_to_leader=round(max_cos, 5),
            n_dests=[len(vecs[u]) for u in members],
            kind="identical" if exact else "near-identical",
        ))
    clusters.sort(key=lambda c: -c["follower_stake_share"])
    return dict(clusters=clusters, trivial_single_dest=trivial, n_pairs=n_pairs,
                n_clusters=len(clusters), n_trivial=len(trivial))


# --------------------------------------------------------------------------- #
# 3) the subnet audit
# --------------------------------------------------------------------------- #

GRADE_BOUNDS = [(15, "A"), (30, "B"), (45, "C"), (60, "D"), (101, "F")]


def audit_subnet(sub: dict, top_influence: int = 3) -> dict:
    n, stake, permit, active, W, B, owner = subnet_vectors(sub)
    params = YumaParams.from_hyper(sub.get("hyper"))
    out, _ = replay_subnet(sub, bonds_prev=None)

    # ---- the set of permitted validators and the stake that actually votes ---
    permit_uids = [int(v["uid"]) for v in sub["validators"] if v.get("permit")]
    voting = [v for v in sub["validators"] if v.get("permit") and v.get("active") and v.get("weights")]
    voting_uids = [int(v["uid"]) for v in voting]
    voting_stake = sum(out.active_stake[u] for u in voting_uids)  # normalised share that reaches consensus
    total_active_stake = sum(out.active_stake)  # = 1.0 if any
    stake_share = {u: out.active_stake[u] for u in range(n)}

    # ---- concentration -------------------------------------------------------
    shares = sorted([s for s in out.active_stake if s > 0], reverse=True)
    cum, k50 = 0.0, None
    for i, s in enumerate(shares):
        cum += s
        if cum >= 0.5:
            k50 = i + 1
            break
    hhi = sum(s * s for s in shares)
    effective_validators = (1.0 / hhi) if hhi > 0 else 0.0
    top1_share = shares[0] if shares else 0.0

    n_permit = len(permit_uids)
    n_active_permit = sum(1 for v in sub["validators"] if v.get("permit") and v.get("active"))
    n_with_weights = len(voting_uids)
    participation = (n_with_weights / n_permit) if n_permit else 0.0
    participation_gap = 1.0 - participation

    # ---- clone clusters -----------------------------------------------------
    cc = clone_clusters(voting, stake_share, sum(stake_share[u] for u in voting_uids) or 1.0)
    # NOTE: stake_share passed here is the *normalised active stake*; clones are
    # measured relative to the stake of the voting validators.
    follower_exposure = min(1.0, sum(c["follower_stake_share"] for c in cc["clusters"]))

    # ---- influence: replay without each top validator ----------------------
    infl = []
    order = sorted(voting_uids, key=lambda u: -out.active_stake[u])[:top_influence]
    for u in order:
        p2 = list(permit)
        p2[u] = False
        o2 = yuma_epoch(stake, W, p2, active, owner_uid=owner, params=params)
        tv = total_variation(out.incentive, o2.incentive)
        infl.append(dict(uid=u, stake_share=round(out.active_stake[u], 6), influence_tv=round(tv, 6)))

    sole_decider = 1.0 if k50 == 1 else 0.0
    risk_raw = 100.0 * (0.45 * follower_exposure + 0.30 * sole_decider + 0.25 * participation_gap)
    risk_index = round(risk_raw, 1)
    grade = next(g for b, g in GRADE_BOUNDS if risk_index < b)

    flags = []
    if k50 == 1:
        flags.append("single-validator-control")
    if cc["n_clusters"] > 0:
        flags.append("clone-clusters")
    if participation < 0.75:
        flags.append("validator-participation-gap")
    if n_with_weights == 0:
        flags.append("no-weights")

    return dict(
        netuid=int(sub["netuid"]), n_neurons=int(sub["n_neurons"]), tempo=int(sub.get("tempo", 0)),
        block=int(sub.get("block", 0)),
        n_permit=n_permit, n_active_permit=n_active_permit, n_with_weights=n_with_weights,
        n_voting=len(voting_uids), voting_stake_share=round(sum(out.active_stake[u] for u in voting_uids), 6),
        top1_stake_share=round(top1_share, 6), nakamoto_50=k50,
        effective_validators=round(effective_validators, 2), hhi=round(hhi, 4),
        participation=round(participation, 4), participation_gap=round(participation_gap, 4),
        n_clusters=cc["n_clusters"], n_clone_pairs=cc["n_pairs"], n_trivial_single_dest=cc["n_trivial"],
        clone_follower_stake_share=round(follower_exposure, 6),
        clusters=cc["clusters"], influence=infl,
        risk_index=risk_index, grade=grade, flags=flags,
        n_destinations=len({d for v in voting for d, _ in v["weights"]}),
    )


def audit_snapshot(snap: dict, top_influence: int = 2) -> dict:
    """Audit every subnet of a snapshot and aggregate."""
    per = {}
    for sub in iter_subnets(snap):
        per[int(sub["netuid"])] = audit_subnet(sub, top_influence=top_influence)

    vals = list(per.values())
    with_weights = [a for a in vals if a["n_with_weights"] > 0]
    clones = [a for a in with_weights if a["n_clusters"] > 0]
    sole = [a for a in with_weights if a["nakamoto_50"] == 1]
    k50s = sorted(a["nakamoto_50"] for a in with_weights if a["nakamoto_50"])
    follower_total_stake = sum(a["clone_follower_stake_share"] for a in with_weights)

    agg = dict(
        n_subnets=len(vals),
        n_subnets_with_weights=len(with_weights),
        n_permit_validators=sum(a["n_permit"] for a in vals),
        n_voting_validators=sum(a["n_with_weights"] for a in vals),
        n_subnets_with_clone_clusters=len(clones),
        n_clone_clusters=sum(a["n_clusters"] for a in with_weights),
        n_clone_pairs=sum(a["n_clone_pairs"] for a in with_weights),
        n_sole_decider_subnets=len(sole),
        median_nakamoto_50=(k50s[len(k50s) // 2] if k50s else None),
        sum_clone_follower_stake_share=round(follower_total_stake, 4),
        n_subnets_flagged=sum(1 for a in with_weights if a["flags"]),
        mean_risk_index=round(sum(a["risk_index"] for a in with_weights) / max(1, len(with_weights)), 1),
    )

    # rankings
    by_clone = sorted(with_weights, key=lambda a: -a["clone_follower_stake_share"])
    for a in by_clone:
        a["top_cluster"] = a["clusters"][0] if a["clusters"] else None

    return dict(aggregate=agg, per_subnet=per,
                ranking_clone_exposure=[a["netuid"] for a in by_clone[:15]],
                ranking_risk_index=[a["netuid"] for a in sorted(with_weights, key=lambda a: -a["risk_index"])[:15]])
