#!/usr/bin/env python3
"""Reproducible benchmark + live audit for Sieve.

  python3 bench/run_benchmark.py

Reads  data/snapshot_mainnet_9805438.json  (captured from Bittensor Finney,
        blocks 9,805,438-9,805,491, 2026-12-26 16:22-16:31 KST)
Writes bench/results.json  (all numbers quoted in the README and the dashboard)

Deterministic: every simulation is seeded (SEED).  Stdlib only.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from sieve import __version__                                   # noqa: E402
from sieve.audit import (audit_snapshot, audit_subnet, iter_subnets, load_snapshot,
                         validate_replay)                        # noqa: E402
from sieve import simulate as S                                 # noqa: E402

SNAPSHOT = os.path.join(REPO, "data", "snapshot_mainnet_9805438.json")
OUT = os.path.join(HERE, "results.json")
SEED = 20261226


def main():
    t_all = time.time()
    snap = load_snapshot(SNAPSHOT)
    subnets = list(iter_subnets(snap))
    blocks = [int(s.get("block", 0)) for s in subnets]
    meta = dict(
        sieve_version=__version__,
        generated_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        python=platform.python_version(),
        seed=SEED,
        snapshot=os.path.relpath(SNAPSHOT, REPO),
        snapshot_schema=snap["schema"],
        chain=snap.get("chain"),
        block_min=min(blocks), block_max=max(blocks),
        captured_at=snap.get("captured_at"),
        n_subnets=len(subnets),
        algorithm="classic Yuma Consensus replay (docs/internals/consensus; run_epoch.rs classic path)",
        note="Weights, stakes, permits, bonds, consensus, incentive and dividends are live chain reads; "
             "simulations are synthetic (declared parameters, seeded).",
    )

    # ------------------------------------------------------------------ #
    # 1) replay validation: our Yuma replay vs the chain's own numbers
    # ------------------------------------------------------------------ #
    t0 = time.time()
    val_rows = []
    for sub in subnets:
        if not any(v.get("permit") for v in sub["validators"]):
            continue
        if not any(v.get("weights") for v in sub["validators"]):
            continue
        v = validate_replay(sub)
        v["netuid"] = int(sub["netuid"])
        val_rows.append(v)
    replay_time = time.time() - t0
    max_cons = max(r["max_abs_consensus"] for r in val_rows)
    max_inc = max(r["max_abs_incentive"] for r in val_rows)
    max_div = max(r["max_abs_dividends"] for r in val_rows)
    import statistics as st
    def cls_of(sub):
        h = sub.get("hyper") or {}
        return ("yuma3" if h.get("Yuma3On") else "classic",
                "single" if h.get("MaxAllowedValidators") == 1 else "multi")

    cat = {}
    for r in val_rows:
        sub = snap["subnets"][str(r["netuid"])]
        c = "%s-%s" % cls_of(sub)
        d = cat.setdefault(c, dict(n=0, cons_inc_ok=0, div_ok=0))
        d["n"] += 1
        if r["max_abs_consensus"] <= 1e-3 and r["max_abs_incentive"] <= 1e-3:
            d["cons_inc_ok"] += 1
        if r["max_abs_dividends"] <= 1e-3:
            d["div_ok"] += 1
    classic_multi = [r for r in val_rows if cls_of(snap["subnets"][str(r["netuid"])]) == ("classic", "multi")]
    ok_rows = [r for r in classic_multi
               if r["max_abs_consensus"] <= 1e-3 and r["max_abs_incentive"] <= 1e-3 and r["max_abs_dividends"] <= 1e-3]
    replay = dict(
        n_subnets_validated=len(val_rows),
        consensus_incentive_within_1e3=sum(1 for r in val_rows if r["max_abs_consensus"] <= 1e-3 and r["max_abs_incentive"] <= 1e-3),
        dividends_within_1e3=sum(1 for r in val_rows if r["max_abs_dividends"] <= 1e-3),
        by_class=cat,
        classic_multi_n=len(classic_multi),
        classic_multi_all_within_1e3=len(ok_rows),
        classic_multi_median_abs_dividends=round(st.median([r["max_abs_dividends"] for r in classic_multi]), 6),
        classic_multi_max_abs_dividends=max([r["max_abs_dividends"] for r in classic_multi]),
        classic_multi_max_abs_consensus=max([r["max_abs_consensus"] for r in classic_multi]),
        classic_multi_max_abs_incentive=max([r["max_abs_incentive"] for r in classic_multi]),
        max_abs_consensus_all=max_cons,
        max_abs_incentive_all=max_inc,
        max_abs_dividends_all=max_div,
        median_max_abs_dividends_all=round(st.median(r["max_abs_dividends"] for r in val_rows), 6),
        worst_classic_multi=[dict(netuid=r["netuid"], max_abs_consensus=r["max_abs_consensus"],
                                  max_abs_incentive=r["max_abs_incentive"], max_abs_dividends=r["max_abs_dividends"])
                             for r in sorted(classic_multi, key=lambda r: -(r["max_abs_dividends"] + r["max_abs_consensus"]))[:5]],
        seconds=round(replay_time, 2),
        note="classic-multi = subnets with Yuma3On=0 and MaxAllowedValidators>1: the exact code path this replay implements.",
    )

    # ------------------------------------------------------------------ #
    # 2) live audit over all subnets
    # ------------------------------------------------------------------ #
    t0 = time.time()
    audit = audit_snapshot(snap, top_influence=2)
    audit_time = time.time() - t0

    per_rows = []
    for nu, a in audit["per_subnet"].items():
        per_rows.append(dict(
            netuid=a["netuid"], n_neurons=a["n_neurons"], n_permit=a["n_permit"], n_with_weights=a["n_with_weights"],
            top1_stake_share=a["top1_stake_share"], nakamoto_50=a["nakamoto_50"],
            effective_validators=a["effective_validators"], n_clusters=a["n_clusters"],
            clone_follower_stake_share=a["clone_follower_stake_share"],
            risk_index=a["risk_index"], grade=a["grade"], flags=a["flags"],
        ))

    top_clone = []
    for nu in audit["ranking_clone_exposure"][:12]:
        a = audit["per_subnet"][nu]
        top_clone.append(dict(
            netuid=nu, n_voting=a["n_with_weights"], n_permit=a["n_permit"],
            top1_stake_share=a["top1_stake_share"], nakamoto_50=a["nakamoto_50"],
            effective_validators=a["effective_validators"],
            clone_follower_stake_share=a["clone_follower_stake_share"],
            risk_index=a["risk_index"], grade=a["grade"], flags=a["flags"],
            clusters=a["clusters"][:4], influence=a["influence"],
        ))

    grade_hist = {}
    for r in per_rows:
        grade_hist[r["grade"]] = grade_hist.get(r["grade"], 0) + 1

    audit_out = dict(aggregate=audit["aggregate"], grade_histogram=grade_hist,
                     ranking_clone_exposure=audit["ranking_clone_exposure"],
                     ranking_risk_index=audit["ranking_risk_index"],
                     top_clone_findings=top_clone,
                     per_subnet=[r for r in per_rows if r["n_with_weights"] > 0],
                     seconds=round(audit_time, 2))

    # ------------------------------------------------------------------ #
    # 3) adversarial simulations
    # ------------------------------------------------------------------ #
    copycat = S.sweep_copycat(seed=SEED)
    copycat_conc = S.sweep_copycat_concentration(seed=SEED)
    collusion = S.sweep_collusion(seed=SEED)
    kappa_probe = S.sweep_kappa_probe(seed=SEED)
    sybil = S.sweep_sybil(seed=SEED)

    # flip points for collusion: smallest q at which ring capture > 0.25
    flips = {}
    for k in sorted({round(r["kappa"], 5) for r in collusion}):
        hits = [r["ring_stake_share"] for r in collusion
                if round(r["kappa"], 5) == k and r["ring_total_emission_capture"] > 0.25]
        flips[str(k)] = min(hits) if hits else None

    # timing micro-benchmark: one epoch replay on subnet 1 (256 neurons)
    sub1 = snap["subnets"]["1"]
    from sieve.audit import replay_subnet
    t0 = time.time()
    for _ in range(50):
        replay_subnet(sub1)
    epoch_ms = (time.time() - t0) / 50 * 1000

    sim_out = dict(
        copycat=copycat,
        copycat_concentration=copycat_conc,
        collusion=collusion,
        collusion_flip_points=flips,
        kappa_probe=kappa_probe,
        sybil=sybil,
        summary=dict(
            copycat_premium_vs_honest_avg_at_1pct=next(r["copier_yield_vs_honest_avg"] for r in copycat if r["copier_stake_share"] == 0.01),
            copycat_premium_vs_own_counterfactual_at_5pct=next(r["copier_yield_vs_own_honest_counterfactual"] for r in copycat if r["copier_stake_share"] == 0.05),
            copycat_matches_leader_yield=[r["copier_yield_vs_leader"] for r in copycat],
            sybil_share_single=next(r["operator_miner_emission_share"] for r in sybil if r["copies"] == 1 and not r["dedup"]),
            sybil_share_8_copies=next(r["operator_miner_emission_share"] for r in sybil if r["copies"] == 8 and not r["dedup"]),
            sybil_share_8_copies_dedup=next(r["operator_miner_emission_share"] for r in sybil if r["copies"] == 8 and r["dedup"]),
            sybil_share_32_copies=next(r["operator_miner_emission_share"] for r in sybil if r["copies"] == 32 and not r["dedup"]),
            n_sim_runs=len(copycat) + len(copycat_conc) + len(collusion) + len(sybil) + len(kappa_probe),
        ),
    )

    results = dict(meta=meta, replay_validation=replay, audit=audit_out,
                   simulations=sim_out,
                   timing=dict(epoch_replay_ms_256_neurons=round(epoch_ms, 2),
                               audit_all_subnets_s=round(audit_time, 2),
                               replay_validation_all_subnets_s=round(replay_time, 2)),
                   total_seconds=round(time.time() - t_all, 1))

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)

    print("wrote", OUT, "%.1f KB" % (os.path.getsize(OUT) / 1024))
    print(json.dumps(meta, indent=1))
    print("replay:", {k: v for k, v in replay.items() if k not in ("worst_classic_multi",)})
    print("audit aggregate:", json.dumps(audit["aggregate"]))
    print("grade histogram:", grade_hist)
    print("copycat:", [(r["copier_stake_share"], r["copier_yield_vs_honest_avg"], r["copier_yield_vs_leader"], r["incentive_tv_vs_control"]) for r in copycat])
    print("collusion flips:", flips)
    print("kappa probe:", [(r["kappa"], r["consensus_alive_rate"], r["mean_miners_with_consensus"]) for r in kappa_probe])
    print("sybil:", [(r["copies"], r["dedup"], r["operator_miner_emission_share"]) for r in sybil])
    print("timing:", results["timing"], "total", results["total_seconds"], "s")


if __name__ == "__main__":
    main()
