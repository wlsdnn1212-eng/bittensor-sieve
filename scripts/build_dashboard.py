#!/usr/bin/env python3
"""Build single.html (interactive dashboard) from bench/results.json + the snapshot.

  python3 scripts/build_dashboard.py
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from sieve.audit import (audit_subnet, load_snapshot, replay_subnet, validate_replay)  # noqa: E402

SNAP = os.path.join(REPO, "data", "snapshot_mainnet_9805438.json")
RES = os.path.join(REPO, "bench", "results.json")
TPL = os.path.join(HERE, "dashboard_template.html")
OUT = os.path.join(REPO, "single.html")


def main():
    res = json.load(open(RES, encoding="utf-8"))
    snap = load_snapshot(SNAP)

    # replay error per subnet (for the explorer readout)
    replay_by = {}
    for k, sub in snap["subnets"].items():
        if any(v.get("permit") for v in sub["validators"]) and any(v.get("weights") for v in sub["validators"]):
            v = validate_replay(sub)
            replay_by[int(k)] = dict(cons=v["max_abs_consensus"], inc=v["max_abs_incentive"], div=v["max_abs_dividends"])

    per = res["audit"]["per_subnet"]
    for row in per:
        row["replay"] = replay_by.get(row["netuid"], dict(cons=0.0, inc=0.0, div=0.0))

    # featured subnets: top clone exposure + a few notable ones
    featured_ids = [t["netuid"] for t in res["audit"]["top_clone_findings"][:12]]
    for extra in [1, 30, 13, 21, 56, 64, 75, 114, 103, 4, 6, 9]:
        if extra not in featured_ids and str(extra) in snap["subnets"]:
            featured_ids.append(extra)

    featured = {}
    for nu in featured_ids:
        sub = snap["subnets"][str(nu)]
        out, params = replay_subnet(sub)
        a = audit_subnet(sub, top_influence=2)
        vals = []
        for v in sub["validators"]:
            if not (v.get("permit") and v.get("weights")):
                continue
            vals.append(dict(uid=int(v["uid"]),
                             stake=round(out.active_stake[int(v["uid"])], 6),
                             weights=[[int(d), int(w)] for d, w in v["weights"] if int(w) > 0],
                             consensus=round(out.consensus[int(v["uid"])], 5),
                             dividend=round(float(v.get("chain_dividends") or 0.0), 4)))
        vals.sort(key=lambda x: -x["stake"])
        featured[str(nu)] = dict(
            netuid=int(nu), n_neurons=a["n_neurons"], tempo=int(sub.get("tempo", 0)),
            hyper=sub.get("hyper", {}),
            metrics=dict(n_permit=a["n_permit"], n_with_weights=a["n_with_weights"],
                         top1=a["top1_stake_share"], nakamoto=a["nakamoto_50"],
                         eff=a["effective_validators"], n_clusters=a["n_clusters"],
                         clone=a["clone_follower_stake_share"], risk=a["risk_index"], grade=a["grade"],
                         flags=a["flags"], participation=a["participation"], n_destinations=a["n_destinations"]),
            clusters=a["clusters"], influence=a["influence"],
            validators=vals,
            replay=replay_by.get(int(nu), dict(cons=0.0, inc=0.0, div=0.0)),
        )

    data = dict(
        meta=res["meta"],
        replay=res["replay_validation"],
        audit=dict(aggregate=res["audit"]["aggregate"], grade_histogram=res["audit"]["grade_histogram"],
                   ranking_clone_exposure=res["audit"]["ranking_clone_exposure"],
                   ranking_risk_index=res["audit"]["ranking_risk_index"],
                   top_clone_findings=res["audit"]["top_clone_findings"],
                   per_subnet=per),
        sim=res["simulations"],
        timing=res["timing"],
        featured=featured,
        featured_order=featured_ids,
    )
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    tpl = open(TPL, encoding="utf-8").read()
    html = tpl.replace("/*__SIEVE_DATA__*/null", payload)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(html)
    print("wrote", OUT, "%.1f KB" % (os.path.getsize(OUT) / 1024), "featured", len(featured))


if __name__ == "__main__":
    main()
