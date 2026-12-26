"""Yuma Consensus replay engine (pure Python, stdlib only).

A faithful re-implementation of the *classic* (non-Yuma3, non-liquid-alpha)
Bittensor epoch as documented at

  * https://www.bittensor.com/docs/internals/consensus
  * https://www.bittensor.com/docs/concepts/emissions  ("Yuma Consensus" section)
  * pallets/subtensor/src/epoch/run_epoch.rs + epoch/math.rs

Pipeline (for N neurons, V permitted active validators among them):

  1. active stake       s_i = stake_weight_i if permit_i and active_i else 0, normalised to 1
  2. weight matrix      W      = raw u16 weights, non-permit rows zeroed, diagonal zeroed
                                (except the subnet owner's uid), rows normalised to 1
  3. consensus_j        = stake-weighted median of column j at threshold kappa
                          (= highest w with stake{ i: W_ij >= w } >= kappa)
  4. clipped_ij         = min(W_ij, consensus_j)
  5. validator_trust_i  = sum_j clipped_ij
  6. ranks_j            = sum_i clipped_ij * s_i ;  incentive = ranks / sum(ranks)
  7. weights_for_bonds  = (1 - beta) * W + beta * clipped
  8. delta_ij           = weights_for_bonds_ij * s_i, column-normalised
  9. ema_bonds          = alpha * delta + (1 - alpha) * bonds_prev
     (alpha = 1 - bonds_moving_average / 1_000_000 ; column-normalised)
 10. dividends_i        = sum_j ema_bonds_ij * incentive_j ; normalised to 1
 11. server_emission    = incentive / (sum incentive + sum dividends)
     validator_emission = dividends / (sum incentive + sum dividends)
        (the chain fixes the 50/50 split by normalising both sides and
         re-normalising them jointly - see docs "Emission ratio")

Where this code deliberately differs from the node (documented in the README):

  * float64 arithmetic instead of fixed-point I32F32 / I64F64 -> absolute
    differences of order 1e-3 are expected and were measured against chain state
    (see bench/results.json -> "replay_validation").
  * masks for "outdated weights" (weight set before the destination registered)
    and "recently registered" bonds are not applied - the snapshot does not carry
    per-miner last_update / registration blocks for every destination.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

U16_MAX = 65535.0
DEFAULT_KAPPA = 32767 / 65535.0          # chain default: 32767 (u16) = 0.5
DEFAULT_BONDS_PENALTY = 1.0              # chain default: 65535 (u16) = 1.0 (fully clipped)
DEFAULT_BONDS_MOVING_AVERAGE = 900_000   # alpha = 1 - 900000/1e6 = 0.1


@dataclass(frozen=True)
class YumaParams:
    """Hyper-parameters of one subnet epoch (u16 on chain, floats here)."""

    kappa: float = DEFAULT_KAPPA
    bonds_penalty: float = DEFAULT_BONDS_PENALTY
    bonds_moving_average: int = DEFAULT_BONDS_MOVING_AVERAGE

    @property
    def alpha(self) -> float:
        return 1.0 - self.bonds_moving_average / 1_000_000.0

    @classmethod
    def from_hyper(cls, hyper: Optional[dict]) -> "YumaParams":
        """Build from a snapshot's raw u16 hyper-parameter dict."""
        if not hyper:
            return cls()
        kappa = hyper.get("Kappa")
        bp = hyper.get("BondsPenalty")
        bma = hyper.get("BondsMovingAverage")
        return cls(
            kappa=(kappa / U16_MAX) if kappa is not None else DEFAULT_KAPPA,
            bonds_penalty=(bp / U16_MAX) if bp is not None else DEFAULT_BONDS_PENALTY,
            bonds_moving_average=int(bma) if bma is not None else DEFAULT_BONDS_MOVING_AVERAGE,
        )


# --------------------------------------------------------------------------- #
# small linear algebra helpers (dense, pure python)
# --------------------------------------------------------------------------- #

def _normalise(v: Sequence[float]) -> List[float]:
    tot = float(sum(v))
    if tot <= 0.0:
        return [0.0] * len(v)
    return [x / tot for x in v]


def _col_normalise(m: List[List[float]]) -> List[List[float]]:
    """Divide each column by its sum (zero columns stay zero)."""
    if not m:
        return m
    n_rows, n_cols = len(m), len(m[0])
    sums = [0.0] * n_cols
    for i in range(n_rows):
        row = m[i]
        for j in range(n_cols):
            sums[j] += row[j]
    out = []
    for i in range(n_rows):
        row = m[i]
        out.append([(row[j] / sums[j]) if sums[j] > 0.0 else 0.0 for j in range(n_cols)])
    return out


def _row_normalise(m: List[List[float]]) -> List[List[float]]:
    out = []
    for row in m:
        tot = float(sum(row))
        out.append([x / tot for x in row] if tot > 0.0 else [0.0] * len(row))
    return out


def sparse_to_dense(rows: Iterable[Iterable], n: int) -> List[List[float]]:
    """[(dest, weight), ...] per row -> dense n x n float matrix."""
    out = [[0.0] * n for _ in range(n)]
    for i, row in enumerate(rows):
        for dest, w in row:
            d = int(dest)
            if 0 <= d < n:
                out[i][d] = float(w)
    return out


# --------------------------------------------------------------------------- #
# step 3: stake-weighted median (math.rs::weighted_median_col)
# --------------------------------------------------------------------------- #

def weighted_median(stake: Sequence[float], scores: Sequence[float], kappa: float) -> float:
    """Stake-weighted median of `scores` (stake assumed non-negative, any scale).

    Mirrors math.rs::weighted_median: return the value v such that the stake
    strictly below v is <= (1-kappa) and the stake strictly above v is <=
    (1-kappa).  Equivalently: the highest weight level supported by at least
    kappa of stake (docs eq. 3).
    """
    pairs = sorted((float(scores[i]), float(stake[i])) for i in range(len(stake)) if stake[i] > 0.0)
    if not pairs:
        return 0.0
    total = sum(s for _, s in pairs)
    minority = (1.0 - kappa) * total
    cum = 0.0
    for value, s in pairs:
        cum += s
        if cum > minority:
            return value
    return pairs[-1][0]


def weighted_median_col(stake: Sequence[float], W: List[List[float]], kappa: float) -> List[float]:
    """Column-wise stake-weighted median (= consensus weight per neuron)."""
    if not W:
        return []
    n_cols = len(W[0])
    return [weighted_median(stake, [W[i][j] for i in range(len(W))], kappa) for j in range(n_cols)]


# --------------------------------------------------------------------------- #
# the epoch
# --------------------------------------------------------------------------- #

@dataclass
class EpochOutcome:
    active_stake: List[float] = field(default_factory=list)   # normalised (sum 1)
    consensus: List[float] = field(default_factory=list)
    clipped: List[List[float]] = field(default_factory=list)
    validator_trust: List[float] = field(default_factory=list)
    ranks: List[float] = field(default_factory=list)
    incentive: List[float] = field(default_factory=list)
    weights_for_bonds: List[List[float]] = field(default_factory=list)
    delta_bonds: List[List[float]] = field(default_factory=list)
    ema_bonds: List[List[float]] = field(default_factory=list)
    dividends: List[float] = field(default_factory=list)
    server_emission: List[float] = field(default_factory=list)     # share of total emission
    validator_emission: List[float] = field(default_factory=list)  # share of total emission


def filtered_stake(stake: Sequence[float], permit: Sequence[bool], active: Sequence[bool],
                   min_stake: float = 0.0) -> List[float]:
    """Active, permitted stake, normalised to sum 1 (chain: active_stake)."""
    s = [float(stake[i]) if (permit[i] and active[i] and stake[i] >= min_stake) else 0.0
         for i in range(len(stake))]
    return _normalise(s)


def masked_weights(weights: List[List[float]], permit: Sequence[bool],
                   owner_uid: Optional[int] = None) -> List[List[float]]:
    """Mask non-permit rows, remove self-weight (except owner), row-normalise."""
    n = len(weights)
    out = []
    for i in range(n):
        if not permit[i]:
            out.append([0.0] * n)
            continue
        row = list(weights[i])
        if i != owner_uid:
            row[i] = 0.0
        out.append(row)
    return _row_normalise(out)


def yuma_epoch(stake: Sequence[float], weights: List[List[float]],
               permit: Sequence[bool], active: Sequence[bool],
               owner_uid: Optional[int] = None,
               params: Optional[YumaParams] = None,
               bonds_prev: Optional[List[List[float]]] = None,
               min_stake: float = 0.0) -> EpochOutcome:
    """Run one classic Yuma epoch.

    Parameters
    ----------
    stake      : per-uid stake weight *in stake-weight units* (alpha_stake + tao_stake*tao_weight)
    weights    : dense n x n raw (u16-scale) weight matrix, rows = validators
    permit     : per-uid validator permit
    active     : per-uid activity flag (last update within activity cutoff)
    owner_uid  : subnet owner uid (its self-weight is kept), or None
    params     : YumaParams (defaults = chain mainnet defaults)
    bonds_prev : previous EMA bonds (dense n x n, any column scale). None -> all zero.
    """
    p = params or YumaParams()
    n = len(stake)

    s = filtered_stake(stake, permit, active, min_stake=min_stake)
    W = masked_weights(weights, permit, owner_uid=owner_uid)

    consensus = weighted_median_col(s, W, p.kappa)
    clipped = [[min(W[i][j], consensus[j]) for j in range(n)] for i in range(n)]
    validator_trust = [sum(clipped[i]) for i in range(n)]

    ranks = [sum(clipped[i][j] * s[i] for i in range(n)) for j in range(n)]
    incentive = _normalise(ranks)

    beta = p.bonds_penalty
    wfb = [[(1.0 - beta) * W[i][j] + beta * clipped[i][j] for j in range(n)] for i in range(n)]

    delta = _col_normalise([[wfb[i][j] * s[i] for j in range(n)] for i in range(n)])

    alpha = p.alpha
    if bonds_prev is not None:
        bp = _col_normalise([list(r) for r in bonds_prev])
        ema = [[alpha * delta[i][j] + (1.0 - alpha) * bp[i][j] for j in range(n)] for i in range(n)]
    else:
        ema = delta
    ema = _col_normalise(ema)

    dividends = _normalise([sum(ema[i][j] * incentive[j] for j in range(n)) for i in range(n)])

    combined = sum(incentive) + sum(dividends)
    if combined > 0.0:
        server_emission = [x / combined for x in incentive]
        validator_emission = [x / combined for x in dividends]
    else:
        server_emission = [0.0] * n
        validator_emission = list(s)  # chain fallback: stake proportions

    return EpochOutcome(
        active_stake=s, consensus=consensus, clipped=clipped, validator_trust=validator_trust,
        ranks=ranks, incentive=incentive, weights_for_bonds=wfb, delta_bonds=delta,
        ema_bonds=ema, dividends=dividends,
        server_emission=server_emission, validator_emission=validator_emission,
    )


def dividends_from_stored_bonds(bonds: List[List[float]], incentive: Sequence[float]) -> List[float]:
    """Dividends from the bonds *already stored* by the last epoch.

    The chain stores `ema_bonds` after column max-upscaling, so the stored
    matrix only differs from the EMA matrix by a per-column scale factor;
    column-normalising restores it, and dividends = normalise(B^T incentive).
    This is what the replay-validation uses against the metagraph.
    """
    bn = _col_normalise([list(r) for r in bonds])
    n = len(incentive)
    return _normalise([sum(bn[i][j] * incentive[j] for j in range(n)) for i in range(n)])


def total_variation(a: Sequence[float], b: Sequence[float]) -> float:
    """Total variation distance between two normalised distributions (0..1)."""
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b))
