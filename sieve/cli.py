"""Command-line interface for Sieve.

  python -m sieve validate --snapshot data/snapshot_mainnet_9805438.json
  python -m sieve audit    --snapshot data/snapshot_mainnet_9805438.json --top 12
  python -m sieve audit    --snapshot data/snapshot_mainnet_9805438.json --netuid 1
  python -m sieve simulate --scenario copycat --seed 20261226
  python -m sieve simulate --scenario all --json /tmp/sim.json
  python -m sieve live     --netuid 1 --out my_snapshot.json     (needs `pip install bittensor`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from . import __version__


def _load(path: str) -> dict:
    from .audit import load_snapshot
    return load_snapshot(path)


def cmd_validate(args) -> int:
    from .audit import iter_subnets, validate_replay
    snap = _load(args.snapshot)
    rows = []
    t0 = time.time()
    for sub in iter_subnets(snap):
        if not any(v.get("permit") for v in sub["validators"]):
            continue
        if not any(v.get("weights") for v in sub["validators"]):
            continue
        v = validate_replay(sub)
        h = sub.get("hyper") or {}
        v["netuid"] = int(sub["netuid"])
        v["class"] = ("yuma3" if h.get("Yuma3On") else "classic") + "-" + ("single" if h.get("MaxAllowedValidators") == 1 else "multi")
        rows.append(v)
    print(f"sieve validate  snapshot={args.snapshot}  subnets={len(rows)}  ({time.time()-t0:.1f}s)")
    print()
    print("  class            n   consensus+incentive <=1e-3   dividends <=1e-3")
    for c in sorted({r["class"] for r in rows}):
        rs = [r for r in rows if r["class"] == c]
        a = sum(1 for r in rs if r["max_abs_consensus"] <= 1e-3 and r["max_abs_incentive"] <= 1e-3)
        b = sum(1 for r in rs if r["max_abs_dividends"] <= 1e-3)
        print(f"  {c:<16} {len(rs):>4}   {a:>29}   {b:>18}")
    cm = [r for r in rows if r["class"] == "classic-multi"]
    if cm:
        print()
        print(f"  classic-multi detail: n={len(cm)}  all-three-within-1e-3={sum(1 for r in cm if r['max_abs_consensus']<=1e-3 and r['max_abs_incentive']<=1e-3 and r['max_abs_dividends']<=1e-3)}"
              f"  median |d dividends|={sorted(r['max_abs_dividends'] for r in cm)[len(cm)//2]:.2e}")
    if args.json:
        json.dump(rows, open(args.json, "w"), indent=1)
        print("wrote", args.json)
    return 0


def _print_audit(a: dict) -> None:
    print(f"  SN{a['netuid']:<4} neurons={a['n_neurons']:<5} permit={a['n_permit']:<3} voting={a['n_with_weights']:<3} "
          f"top1={a['top1_stake_share']:.0%}  nakamoto50={a['nakamoto_50']}  eff_validators={a['effective_validators']:.2f}  "
          f"clusters={a['n_clusters']}  clone_follower_stake={a['clone_follower_stake_share']:.1%}  "
          f"risk={a['risk_index']} ({a['grade']})  flags={','.join(a['flags']) or '-'}")
    for c in a["clusters"][:3]:
        print(f"        cluster: leader uid {c['leader']} <- followers {c['followers']}  size={c['size']}  "
              f"follower stake {c['follower_stake_share']:.1%}  {c['kind']}  min cos {c['min_cosine_to_leader']}  dests {c['n_dests']}")
    if a["influence"]:
        print("        influence (TV of incentive if validator removed): "
              + ", ".join(f"uid {x['uid']}:{x['influence_tv']:.4f}" for x in a["influence"]))


def cmd_audit(args) -> int:
    from .audit import audit_snapshot, audit_subnet
    snap = _load(args.snapshot)
    if args.netuid is not None:
        sub = snap["subnets"][str(args.netuid)]
        a = audit_subnet(sub, top_influence=3)
        _print_audit(a)
        if args.json:
            json.dump(a, open(args.json, "w"), indent=1)
        return 0

    res = audit_snapshot(snap, top_influence=2)
    agg = res["aggregate"]
    print(f"sieve audit  snapshot={args.snapshot}  block {snap.get('block')}  subnets={agg['n_subnets']}")
    print(json.dumps(agg, indent=2))
    print()
    print(f"  top {args.top} by clone-follower stake share:")
    for nu in res["ranking_clone_exposure"][:args.top]:
        _print_audit(res["per_subnet"][nu])
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
        print("wrote", args.json)
    return 0


def cmd_simulate(args) -> int:
    from . import simulate as S
    seed = args.seed
    out = {}
    sc = args.scenario
    if sc in ("copycat", "all"):
        out["copycat"] = S.sweep_copycat(seed=seed)
    if sc in ("collusion", "all"):
        out["collusion"] = S.sweep_collusion(seed=seed)
    if sc in ("sybil", "all"):
        out["sybil"] = S.sweep_sybil(seed=seed)
    if sc in ("kappa", "all"):
        out["kappa_probe"] = S.sweep_kappa_probe(seed=seed)

    for name, rows in out.items():
        print("==", name)
        if name == "copycat":
            print("  copier stake   copier yield/honest avg   vs own honest control   vs leader   incentive TV")
            for r in rows:
                print(f"  {r['copier_stake_share']:>10.1%}   {r['copier_yield_vs_honest_avg']:>20}   {r['copier_yield_vs_own_honest_counterfactual']:>22}   {r['copier_yield_vs_leader']:>7}   {r['incentive_tv_vs_control']}")
        elif name == "collusion":
            for r in rows:
                print(f"  kappa={r['kappa']}  ring stake {r['ring_stake_share']:.2f}  capture {r['ring_total_emission_capture']:.3f} "
                      f"(validator {r['ring_validator_emission_share']:.3f} + miner {r['ring_miner_emission_share']:.3f})")
        elif name == "sybil":
            for r in rows:
                print(f"  copies={r['copies']:>2} dedup={r['dedup']!s:<5}  operator miner-emission share {r['operator_miner_emission_share']:.4f}  (x{r['operator_to_uniform_ratio']} uniform)")
        elif name == "kappa_probe":
            for r in rows:
                print(f"  kappa={r['kappa']}  alive={r['consensus_alive_rate']}  mean miners with consensus={r['mean_miners_with_consensus']}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)
        print("wrote", args.json)
    return 0


def cmd_live(args) -> int:
    """Fetch one subnet's state from a live Bittensor endpoint (requires `pip install bittensor`)."""
    try:
        import bittensor as bt  # noqa: F401
    except Exception as exc:  # pragma: no cover
        print("sieve live needs the optional dependency: pip install bittensor")
        print("reason:", exc)
        return 2
    from .chain import collect_live_subnet
    snap = collect_live_subnet(netuid=args.netuid, network=args.network)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(snap, fh)
    print("wrote", args.out, "block", snap.get("block"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sieve", description="Sieve - Bittensor incentive-integrity audit & stress-test harness")
    p.add_argument("--version", action="version", version="sieve " + __version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="replay the last epoch from a snapshot and diff against chain consensus/incentive/dividends")
    v.add_argument("--snapshot", default="data/snapshot_mainnet_9805438.json")
    v.add_argument("--json", default="")
    v.set_defaults(fn=cmd_validate)

    a = sub.add_parser("audit", help="weight-graph integrity audit (clone clusters, concentration, influence)")
    a.add_argument("--snapshot", default="data/snapshot_mainnet_9805438.json")
    a.add_argument("--netuid", type=int, default=None)
    a.add_argument("--top", type=int, default=12)
    a.add_argument("--json", default="")
    a.set_defaults(fn=cmd_audit)

    s = sub.add_parser("simulate", help="adversarial stress tests (copycat / collusion / sybil / kappa)")
    s.add_argument("--scenario", choices=["copycat", "collusion", "sybil", "kappa", "all"], default="all")
    s.add_argument("--seed", type=int, default=20261226)
    s.add_argument("--json", default="")
    s.set_defaults(fn=cmd_simulate)

    l = sub.add_parser("live", help="read one live subnet from a Bittensor endpoint into a snapshot (needs bittensor SDK)")
    l.add_argument("--netuid", type=int, default=1)
    l.add_argument("--network", default="finney")
    l.add_argument("--out", default="live_snapshot.json")
    l.set_defaults(fn=cmd_live)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
