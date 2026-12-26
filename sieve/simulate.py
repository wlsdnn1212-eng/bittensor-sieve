"""Adversarial stress-test simulator for Bittensor subnet incentive graphs.

Deterministic agent-based simulation of a subnet over epochs using the same
classic Yuma Consensus math as `sieve.yuma` (validators x miners form).

Scenarios
---------
copycat     a validator with stake share `a` sets, every epoch, exactly the
            weight vector of the largest honest validator (same-epoch copy).
            How much more dividend-per-stake does copying earn than scoring
            honestly?  (same setup, the copier scores honestly = control)
collusion   a ring of validators with combined stake `q` weights only its own
            `ring_size` miners (quality 0, honest validators give them 0).
            Where does Yuma's kappa-majority clip stop the ring - and where
            does it flip?
sybil       the top miner is split into `m` identical copies (same output).
            How does the operator's share of miner incentive scale with m?
            With `dedup=True` validators split one weight slot across a group
            of identical-output miners (the mitigation).

All parameters are declared in each scenario's output; every run is seeded
(see `bench/run_benchmark.py`, seed 20261226).
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence

from .yuma import DEFAULT_KAPPA, U16_MAX, weighted_median_col, _col_normalise, _normalise

# --------------------------------------------------------------------------- #
# generative helpers
# --------------------------------------------------------------------------- #

def zipf_stakes(n: int, rng: random.Random, exponent: float = 0.8, jitter: float = 0.15) -> List[float]:
    w = [(1.0 / (i + 1) ** exponent) * math.exp(rng.gauss(0.0, jitter)) for i in range(n)]
    return _normalise(w)


def make_qualities(m: int, rng: random.Random) -> List[float]:
    """Latent miner quality in [0, 1] (uniform ranks)."""
    raw = [rng.random() for _ in range(m)]
    order = sorted(range(m), key=lambda j: raw[j])
    q = [0.0] * m
    for rank, j in enumerate(order):
        q[j] = rank / max(1, m - 1)
    return q


def _softmax_row(perceived: Dict[int, float], top: Sequence[int], temp: float) -> List[tuple]:
    mx = max(perceived[j] for j in top)
    exps = {j: math.exp((perceived[j] - mx) / max(temp, 1e-9)) for j in top}
    tot = sum(exps.values())
    return [(j, int(round(U16_MAX * v / tot))) for j, v in exps.items() if v / tot > 1e-4]


def honest_row(q: Sequence[float], rng: random.Random, top_k: int = 16,
               sigma: float = 0.15, temp: float = 0.12) -> List[tuple]:
    """One honest validator's weight vector: noisy top-k, softmax weights."""
    m = len(q)
    perceived = {j: q[j] + rng.gauss(0.0, sigma) for j in range(m)}
    top = sorted(range(m), key=lambda j: -perceived[j])[:top_k]
    return _softmax_row(perceived, top, temp)


def honest_row_dedup(q: Sequence[float], rng: random.Random, groups: Dict[int, int],
                     top_k: int = 16, sigma: float = 0.15, temp: float = 0.12) -> List[tuple]:
    """Honest validator that de-duplicates identical-output miners.

    `groups` maps miner -> group id.  A group competes for a slot as if it were
    one neuron (score = the group's shared perceived quality) and the slot's
    weight is split equally among its members.
    """
    m = len(q)
    perceived = {j: q[j] + rng.gauss(0.0, sigma) for j in range(m)}
    gscore_sum: Dict[int, float] = {}
    members: Dict[int, List[int]] = {}
    for j in range(m):
        g = groups.get(j, j)
        members.setdefault(g, []).append(j)
        gscore_sum[g] = gscore_sum.get(g, 0.0) + perceived[j]
    gscore = {g: gscore_sum[g] / len(members[g]) for g in members}
    top_groups = sorted(gscore, key=lambda g: -gscore[g])[:top_k]
    mx = max(gscore[g] for g in top_groups)
    exps = {g: math.exp((gscore[g] - mx) / max(temp, 1e-9)) for g in top_groups}
    tot = sum(exps.values())
    out = []
    for g in top_groups:
        share = U16_MAX * exps[g] / tot
        mem = members[g]
        each = int(round(share / len(mem)))
        if each <= 0:
            continue
        out.extend((j, each) for j in mem)
    return out


# --------------------------------------------------------------------------- #
# compact (validators x miners) Yuma epoch - mirror of sieve.yuma.yuma_epoch
# --------------------------------------------------------------------------- #

def sim_epoch(S: Sequence[float], Wrows: List[List[float]], bonds: List[List[float]],
              kappa: float, beta: float, alpha: float) -> dict:
    """One epoch on the V x M form (validators x miners), both dense lists of
    floats.  Returns consensus (M), incentive (M), dividends (V), emission split."""
    V = len(Wrows)
    M = len(Wrows[0]) if V else 0
    # row-normalise (weights arrive as raw u16-scale values)
    Wn = []
    for i in range(V):
        row = Wrows[i]
        tot = sum(row)
        Wn.append([x / tot for x in row] if tot > 0 else [0.0] * M)

    cons = weighted_median_col(S, Wn, kappa)
    clipped = [[min(Wn[i][j], cons[j]) for j in range(M)] for i in range(V)]
    vtrust = [sum(clipped[i]) for i in range(V)]
    ranks = [sum(clipped[i][j] * S[i] for i in range(V)) for j in range(M)]
    incentive = _normalise(ranks)

    wfb = [[(1.0 - beta) * Wn[i][j] + beta * clipped[i][j] for j in range(M)] for i in range(V)]
    delta = _col_normalise([[wfb[i][j] * S[i] for j in range(M)] for i in range(V)])
    if bonds is None:
        ema = delta
    else:
        bn = _col_normalise([list(r) for r in bonds])
        ema = [[alpha * delta[i][j] + (1.0 - alpha) * bn[i][j] for j in range(M)] for i in range(V)]
    ema = _col_normalise(ema)
    dividends = _normalise([sum(ema[i][j] * incentive[j] for j in range(M)) for i in range(V)])

    combined = sum(incentive) + sum(dividends)
    if combined > 0:
        server_emission = [x / combined for x in incentive]
        validator_emission = [x / combined for x in dividends]
    else:
        server_emission = [0.0] * M
        validator_emission = list(S)
    return dict(Wn=Wn, consensus=cons, clipped=clipped, validator_trust=vtrust, ranks=ranks,
                incentive=incentive, ema_bonds=ema, dividends=dividends,
                server_emission=server_emission, validator_emission=validator_emission)


def _rows_to_matrix(rows: List[List[tuple]], M: int) -> List[List[float]]:
    W = []
    for row in rows:
        r = [0.0] * M
        for j, w in row:
            r[j] = float(w)
        W.append(r)
    return W


# --------------------------------------------------------------------------- #
# scenario 1: copycat validator
# --------------------------------------------------------------------------- #

def run_copycat(a: float, seed: int = 20261226, n_honest: int = 15, n_miners: int = 64,
                epochs: int = 48, burn: int = 24, top_k: int = 12, sigma: float = 0.15,
                temp: float = 0.12, kappa: float = DEFAULT_KAPPA, beta: float = 1.0,
                bonds_moving_average: int = 900_000, leader_share: float = 0.50) -> dict:
    """Treatment: validator index V-1 sets its weights to the leader's (largest
    honest stake) current-epoch weight vector, copied after evaluation.
    Control: the same validator scores honestly with its own noisy evaluation.

    Stake layout: the leader holds `leader_share * (1-a)` of active stake, the
    other honest validators share the rest by a Zipf law, the copier holds `a`.
    """
    alpha = 1.0 - bonds_moving_average / 1_000_000.0
    base = random.Random(seed)
    q = make_qualities(n_miners, base)
    rest = zipf_stakes(n_honest - 1, base)
    stakes = ([leader_share * (1.0 - a)]
              + [x * (1.0 - leader_share) * (1.0 - a) for x in rest]
              + [a])
    V = n_honest + 1
    leader = 0  # largest stake by construction

    def honest_for(epoch: int, i: int) -> List[tuple]:
        return honest_row(q, random.Random(seed * 7919 + epoch * 131 + i), top_k=top_k, sigma=sigma, temp=temp)

    def run(copier: bool):
        bonds = None
        rec = []
        for t in range(epochs):
            rows = [honest_for(t, i) for i in range(n_honest)]
            if copier:
                rows.append(list(rows[leader]))          # same-epoch copy of the leader
            else:
                rows.append(honest_for(t, V - 1))
            W = _rows_to_matrix(rows, n_miners)
            out = sim_epoch(stakes, W, bonds, kappa, beta, alpha)
            bonds = out["ema_bonds"]
            if t >= burn:
                rec.append(out)
        return rec

    treat = run(True)
    ctrl = run(False)
    copier = V - 1

    def avg(xs):
        return sum(xs) / max(1, len(xs))

    def yields(rec):
        yc = avg([r["dividends"][copier] / stakes[copier] for r in rec])
        yh = avg([sum(r["dividends"][i] / stakes[i] for i in range(n_honest)) / n_honest for r in rec])
        yl = avg([r["dividends"][leader] / stakes[leader] for r in rec])
        return yc, yh, yl

    yc_t, yh_t, yl_t = yields(treat)
    yc_c, yh_c, _ = yields(ctrl)
    tv = avg([0.5 * sum(abs(x - y) for x, y in zip(r["incentive"], c["incentive"]))
              for r, c in zip(treat, ctrl)])
    loss = avg([sum(r["dividends"][:n_honest]) for r in ctrl]) - avg([sum(r["dividends"][:n_honest]) for r in treat])
    base_h = avg([sum(r["dividends"][:n_honest]) for r in ctrl])
    return dict(
        scenario="copycat", copier_stake_share=a, leader_stake_share=round(leader_share * (1 - a), 4),
        n_honest=n_honest, n_miners=n_miners, epochs=epochs, burn_in=burn, top_k=top_k,
        sigma=sigma, temp=temp, kappa=round(kappa, 5), bonds_penalty=beta,
        copier_dividend_share=round(avg([r["dividends"][copier] for r in treat]), 5),
        copier_yield_per_stake=round(yc_t, 3),
        leader_yield_per_stake=round(yl_t, 3),
        honest_mean_yield_per_stake=round(yh_t, 3),
        copier_yield_vs_honest_avg=round(yc_t / yh_t, 4) if yh_t else None,
        copier_yield_vs_own_honest_counterfactual=round(yc_t / yc_c, 4) if yc_c else None,
        copier_yield_vs_leader=round(yc_t / yl_t, 4) if yl_t else None,
        honest_validator_emission_share_loss=round(loss / base_h, 4) if base_h else None,
        incentive_tv_vs_control=round(tv, 5),
    )


def sweep_copycat(seed: int = 20261226, a_values: Optional[List[float]] = None, **kw) -> List[dict]:
    if a_values is None:
        a_values = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
    out = []
    for a in a_values:
        out.append(run_copycat(a, seed=seed, **kw))
    return out


def sweep_copycat_concentration(seed: int = 20261226, leader_shares: Optional[List[float]] = None,
                                a: float = 0.05, **kw) -> List[dict]:
    """Copy premium as a function of how dominant the leader is."""
    if leader_shares is None:
        leader_shares = [0.20, 0.35, 0.50, 0.60]
    return [run_copycat(a, seed=seed, leader_share=ls, **kw) for ls in leader_shares]


# --------------------------------------------------------------------------- #
# scenario 2: collusion ring (cabal) vs kappa
# --------------------------------------------------------------------------- #

def run_collusion(q_ring: float, ring_size: int = 4, seed: int = 20261226, n_honest: int = 12,
                  n_honest_miners: int = 56, epochs: int = 40, burn: int = 20, top_k: Optional[int] = None,
                  sigma: float = 0.15, temp: float = 0.25, kappa: float = DEFAULT_KAPPA,
                  beta: float = 1.0, bonds_moving_average: int = 900_000) -> dict:
    alpha = 1.0 - bonds_moving_average / 1_000_000.0
    if top_k is None:
        top_k = n_honest_miners                 # dense honest scoring: every honest miner gets weight
    base = random.Random(seed)
    q_h = make_qualities(n_honest_miners, base)
    q = list(q_h) + [0.0] * ring_size           # ring miners: no genuine utility
    M = n_honest_miners + ring_size
    stakes_h = [s * (1.0 - q_ring) for s in zipf_stakes(n_honest, base)]
    stakes_r = [q_ring / ring_size] * ring_size
    stakes = stakes_h + stakes_r
    V = n_honest + ring_size
    ring_validators = list(range(n_honest, V))
    ring_miners = list(range(n_honest_miners, M))

    bonds = None
    rec = []
    for t in range(epochs):
        # honest validators evaluate only the honest miners (q_h) -> ring miners get 0 from them
        rows = [honest_row(q_h, random.Random(seed * 7919 + t * 131 + i), top_k=top_k, sigma=sigma, temp=temp)
                for i in range(n_honest)]
        # ring validators: uniform weight over their own ring miners only
        ring_row = [(m, int(round(U16_MAX / ring_size))) for m in ring_miners]
        rows.extend([ring_row] * ring_size)
        out = sim_epoch(stakes, _rows_to_matrix(rows, M), bonds, kappa, beta, alpha)
        bonds = out["ema_bonds"]
        if t >= burn:
            rec.append(out)

    def avg(xs):
        return sum(xs) / max(1, len(xs))

    ring_div = avg([sum(r["validator_emission"][i] for i in ring_validators) for r in rec])
    ring_inc = avg([sum(r["server_emission"][j] for j in ring_miners) for r in rec])
    ring_total_capture = ring_div + ring_inc
    honest_miner_inc = avg([sum(r["server_emission"][:n_honest_miners]) for r in rec])
    return dict(
        scenario="collusion", ring_stake_share=q_ring, ring_size=ring_size, kappa=round(kappa, 5),
        n_honest=n_honest, n_honest_miners=n_honest_miners, epochs=epochs, burn_in=burn, top_k=top_k,
        ring_validator_emission_share=round(ring_div, 5),
        ring_miner_emission_share=round(ring_inc, 5),
        ring_total_emission_capture=round(ring_total_capture, 5),
        fair_share_if_stake_proportional=q_ring,
        capture_to_fair_ratio=round(ring_total_capture / q_ring, 4) if q_ring > 0 else None,
        honest_miner_emission_share=round(honest_miner_inc, 5),
    )


def sweep_collusion(seed: int = 20261226, q_values: Optional[List[float]] = None,
                    kappas: Optional[List[float]] = None, **kw) -> List[dict]:
    if q_values is None:
        q_values = [0.05, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
    if kappas is None:
        kappas = [0.35, 0.5, 0.65]
    out = []
    for k in kappas:
        for qr in q_values:
            out.append(run_collusion(qr, kappa=k, seed=seed, **kw))
    return out


# --------------------------------------------------------------------------- #
# scenario 2b: kappa vs sparse validators (consensus collapse probe)
# --------------------------------------------------------------------------- #

def run_kappa_probe(kappa: float, seed: int = 20261226, n_validators: int = 12, n_miners: int = 56,
                    top_k: int = 10, sigma: float = 0.15, temp: float = 0.12,
                    epochs: int = 40, burn: int = 20, beta: float = 1.0,
                    bonds_moving_average: int = 900_000) -> dict:
    """Honest subnet, sparse validators (each scores top_k of n_miners).
    Raises the consensus threshold kappa and records how often consensus
    survives at all (a column needs >= kappa of stake supporting a positive
    weight; with sparse scorers a high kappa can zero the whole consensus)."""
    alpha = 1.0 - bonds_moving_average / 1_000_000.0
    base = random.Random(seed)
    q = make_qualities(n_miners, base)
    stakes = zipf_stakes(n_validators, base)
    bonds = None
    alive = 0
    total = 0
    zero_incentive_epochs = 0
    cons_counts = []
    for t in range(epochs):
        rows = [honest_row(q, random.Random(seed * 7919 + t * 131 + i), top_k=top_k, sigma=sigma, temp=temp)
                for i in range(n_validators)]
        out = sim_epoch(stakes, _rows_to_matrix(rows, n_miners), bonds, kappa, beta, alpha)
        bonds = out["ema_bonds"]
        if t >= burn:
            total += 1
            if sum(out["incentive"]) > 0:
                alive += 1
            else:
                zero_incentive_epochs += 1
            cons_counts.append(sum(1 for c in out["consensus"] if c > 0))
    return dict(scenario="kappa_probe", kappa=round(kappa, 4), n_validators=n_validators, n_miners=n_miners,
                top_k=top_k, epochs=epochs, burn_in=burn,
                consensus_alive_rate=round(alive / max(1, total), 4),
                epochs_with_zero_miner_incentive=zero_incentive_epochs,
                mean_miners_with_consensus=round(sum(cons_counts) / max(1, len(cons_counts)), 3))


def sweep_kappa_probe(seed: int = 20261226, kappas: Optional[List[float]] = None, **kw) -> List[dict]:
    if kappas is None:
        kappas = [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70]
    return [run_kappa_probe(k, seed=seed, **kw) for k in kappas]


# --------------------------------------------------------------------------- #
# scenario 3: sybil miner split (identical outputs) + de-dup mitigation
# --------------------------------------------------------------------------- #

def run_sybil(m: int, seed: int = 20261226, n_miners: int = 64, n_validators: int = 12,
              epochs: int = 40, burn: int = 20, top_k: int = 12, sigma: float = 0.15,
              temp: float = 0.12, kappa: float = DEFAULT_KAPPA, beta: float = 1.0,
              bonds_moving_average: int = 900_000, dedup: bool = False) -> dict:
    alpha = 1.0 - bonds_moving_average / 1_000_000.0
    base = random.Random(seed)
    # attacker holds the best miner; it splits into m UIDs with identical output
    # -> same quality.  Total neurons stay n_miners: replace m-1 of the others.
    honest_n = n_miners - m
    q_h = make_qualities(honest_n, base)
    attacker_quality = max(q_h) + 0.05 if q_h else 0.5
    q = list(q_h) + [attacker_quality] * m
    M = n_miners
    attacker = list(range(honest_n, M))
    groups = {}
    if dedup:
        for j in attacker:
            groups[j] = honest_n  # one group id for the whole clone set
    stakes = zipf_stakes(n_validators, base)
    bonds = None
    rec = []
    for t in range(epochs):
        rows = []
        for i in range(n_validators):
            rng = random.Random(seed * 7919 + t * 131 + i)
            if dedup:
                rows.append(honest_row_dedup(q, rng, groups, top_k=top_k, sigma=sigma, temp=temp))
            else:
                rows.append(honest_row(q, rng, top_k=top_k, sigma=sigma, temp=temp))
        out = sim_epoch(stakes, _rows_to_matrix(rows, M), bonds, kappa, beta, alpha)
        bonds = out["ema_bonds"]
        if t >= burn:
            rec.append(out)

    def avg(xs):
        return sum(xs) / max(1, len(xs))

    share = avg([sum(r["server_emission"][j] for j in attacker) for r in rec])
    per_copy = share / m
    return dict(
        scenario="sybil", copies=m, dedup=dedup, n_miners=n_miners, n_validators=n_validators,
        epochs=epochs, burn_in=burn, top_k=top_k,
        operator_miner_emission_share=round(share, 5),
        operator_per_copy_share=round(per_copy, 5),
        fair_share_if_uniform=round(1.0 / n_miners, 5),
        operator_to_uniform_ratio=round(share * n_miners, 3),
    )


def sweep_sybil(seed: int = 20261226, copies: Optional[List[int]] = None, **kw) -> List[dict]:
    if copies is None:
        copies = [1, 2, 4, 8, 16, 32]
    out = []
    for m in copies:
        out.append(run_sybil(m, seed=seed, dedup=False, **kw))
    for m in copies:
        out.append(run_sybil(m, seed=seed, dedup=True, **kw))
    return out
