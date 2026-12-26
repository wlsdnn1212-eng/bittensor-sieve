# Sieve — incentive-integrity audit & stress-test harness for Bittensor subnets

**Sieve replays Bittensor's Yuma Consensus from live chain state, audits the validator
weight graph of all 145 mainnet subnets for clone clusters, concentration and dormant
validators — and stress-tests the incentive mechanism against copiers, collusion rings
and sybil miners before miners find the hole.**

Track: *Developer Tools & Infrastructure* — 2026 Bittensor Global Hackathon (HackQuest) · solo · MIT.

- Live snapshot: **Finney mainnet**, blocks **9,805,438 – 9,805,491** (2026‑12‑26 16:22–16:31 KST)
- Pure Python stdlib core (no numpy); optional live adapter uses the `bittensor` SDK, read‑only
- One command reproduces every number: `python3 bench/run_benchmark.py` → `bench/results.json`
- Interactive explorer: [`single.html`](single.html) (open it in a browser; no build step)
- Docs: [`docs/Sieve_Report.pdf`](docs/Sieve_Report.pdf) · [`docs/Sieve_Pitch_Deck.pdf`](docs/Sieve_Pitch_Deck.pdf) · demo video in the submission

---

## Why

Yuma Consensus (docs: [internals/consensus](https://www.bittensor.com/docs/internals/consensus),
[concepts/emissions](https://www.bittensor.com/docs/concepts/emissions)) turns the validators'
weight matrix into miner incentive and validator dividends:

1. **consensus** per miner = stake-weighted median at threshold κ (mainnet default 32767/65535 ≈ 0.5)
2. weights above consensus are **clipped**, ranks → **incentive**; EMA **bonds** → **dividends**

Subnet owners and validator operators have no easy way to ask the questions that this design raises:

- Are validators really producing independent judgements, or are they **copying** one weight vector?
- How many validators does it take to **control consensus** on my subnet?
- If a 30 % collusion ring appeared tomorrow, **what would it capture**? Where is the flip point?
- If a top miner splits into 8 identical UIDs, **what happens to miner incentive**?

Sieve answers them from live data and with a deterministic simulator that uses the same math.

---

## What Sieve does

| command | what it does |
|---|---|
| `python3 -m sieve validate --snapshot <file>` | replays the last epoch from stored weights/stakes/bonds and **diffs** against the metagraph's own `consensus`, `incentive`, `dividends` |
| `python3 -m sieve audit --snapshot <file>` | audits every subnet: clone clusters, Nakamoto‑50, effective validators, participation, influence, risk index |
| `python3 -m sieve audit --snapshot <file> --netuid 1` | one subnet in detail (clusters, influence) |
| `python3 -m sieve simulate --scenario copycat\|collusion\|sybil\|kappa\|all` | seeded adversarial stress tests |
| `python3 -m sieve live --netuid 1 --out live.json` | optional: read a live subnet from a Bittensor endpoint into a snapshot (`pip install bittensor`) |
| `python3 bench/run_benchmark.py` | all of the above + timing → `bench/results.json` |
| `python3 -m unittest discover -s tests -v` | 21 unit tests (stdlib only) |

### Audit metrics (measured on chain state, not accusations)

- **clone cluster** — validators whose weight vectors are identical after normalisation
  (same destination set, same weight ratios within 0.5 % of max) or cosine ≥ 0.9995 with
  ≥ 2 destinations. Single-destination rows are reported separately as *trivial*: two
  validators both weighting one miner produce cosine 1.0 for free.
  *Identical vectors can be benign convergence on obvious winners — treat as a review signal.*
- **clone follower stake share** — share of voting stake held by the followers (not the leader) of clone clusters.
- **Nakamoto-50** — fewest validators whose cumulative active stake reaches 50 % (κ on mainnet).
- **effective validators** — 1 / Σ sᵢ² (stake Herfindahl).
- **influence** — total-variation distance between the incentive vector and the incentive vector
  recomputed with that validator removed (Yuma replay).
- **Sieve risk index** (heuristic, 0–100) = `100 × (0.45·clone_follower_stake_share + 0.30·[Nakamoto50=1] + 0.25·participation_gap)`;
  grades A (<15) … F (≥60). The formula is deliberately simple and disclosed; it is not a verdict.

### Simulator scenarios (synthetic, seeded, declared parameters)

| scenario | setup | question |
|---|---|---|
| **copycat** | 16 validators (leader 50 % of stake), 64 miners, each honest validator scores top‑12 with noise; a validator with stake share `a` sets, every epoch, exactly the leader's current weight vector | what does copying earn per stake vs scoring honestly? |
| **collusion** | 12 honest validators (dense scoring) + ring of 4 validators with combined stake `q` that weight only their own 4 miners (quality 0) | where does Yuma stop the ring — and where does it flip? |
| **sybil** | the best miner splits into `m` UIDs with identical output; honest validators score by noisy quality (`dedup=True`: validators group identical outputs and split one slot) | how does operator miner-emission share scale with m? |
| **kappa probe** | honest subnet, sparse validators (top‑10 of 56 miners), κ swept 0.30–0.70 | how does κ change how many miners receive consensus? |

---

## Headline results (all reproducible from `bench/results.json`, seed 20261226)

### 1. Replay validation — the re-implementation is checked against the chain, not asserted

Sieve's pure-Python classic Yuma epoch is compared with the metagraph's own stored values
for every subnet with weights (144):

| class | n | consensus + incentive within 1e‑3 | dividends within 1e‑3 |
|---|---:|---:|---:|
| **classic, multi-validator** (Yuma3On=0, MaxAllowedValidators>1) — the exact code path replay implements | 84 | 68 | **77** (median abs error 2.4e‑5) |
| Yuma3, multi-validator | 49 | 39 | 3 |
| single-validator subnets (classic + Yuma3) | 11 | 0 | 0 |

- On the classic multi-validator class **67 / 84 subnets reproduce all three numbers within 1e‑3**;
  median \|Δ dividends\| = 2.4e‑5.
- Mismatches are not hidden: Yuma3 subnets use a different bond/dividend computation
  (`compute_bonds`, per-pair scaling) that Sieve does not implement; single-validator subnets
  store consensus = 0 on chain for every neuron; the rest are large outliers consistent with
  weight state changing between the last epoch and the snapshot (e.g. SN63: chain consensus
  points at uid 18 while the current weight rows point at uid 110) or with the outdated-weight /
  recently-registered masks we do not apply.
- Full fault list: `bench/results.json → replay_validation`.

### 2. Live audit — 145 subnets, block 9,805,438–9,805,491

| metric | value |
|---|---:|
| subnets / with weights | 145 / 143 |
| permitted validators / voting (active + weights) | 1,364 / 896 |
| subnets where **one validator holds ≥ 50 %** of active stake (Nakamoto‑50 = 1) | **107** of 143 |
| median top‑1 validator stake share | **64.5 %** |
| subnets with ≥ 1 structured **clone cluster** | **75** (85 clusters, 1,638 clone pairs) |
| subnets with a validator-participation gap (< 75 % of permitted validators vote) | 53 (104 have any permitted validator not voting) |
| grade histogram A/B/C/D/F | 14 / 14 / 69 / 41 / 7 |

Largest clone clusters by follower stake share (leader ← followers, all identical after normalisation):

| subnet | cluster | kind | follower stake |
|---|---|---|---:|
| SN64 | uid 1 ← 12 followers (15 destinations each) | identical | 71.9 % |
| SN61 | uid 161 ← 6 followers (~128 destinations) | near‑identical | 70.5 % |
| SN6 | uid 114 ← 8 followers (44 destinations) | identical | 65.7 % |
| SN80 | uid 44 ← 9 followers (18 destinations) | identical | 63.1 % |
| SN125 | uid 203 ← 10 followers (4 destinations) | identical | 62.7 % |
| SN75 | uid 0 ← 10 followers (142 destinations) | near‑identical | 62.5 % |

See `single.html` → *Live audit* for the weight heat‑map, similarity matrix and full cluster list per subnet.

### 3. Stress tests — what the simulator shows

**Copycat validator** (leader holds 50 % of stake; the copier sets the leader's exact weights):

| copier stake | copier yield / honest avg yield | vs its own honest counterfactual | vs leader yield | incentive TV vs control |
|---:|---:|---:|---:|---:|
| 0.5 % | 2.05× | 2.18× | 1.00 | 0.068 |
| 5 % | 2.04× | 2.07× | 1.00 | 0.097 |
| 10 % | 2.04× | 1.94× | 1.00 | 0.146 |
| 30 % | 2.01× | 1.31× | 1.00 | 0.360 |

- Copying the leader earns **exactly the leader's dividend per stake** (ratio 1.000 in every run) —
  a zero-evaluation free ride worth ~2× the average honest validator's yield in this model.
- The copier's pull on the *miner emission* grows with its stake: a 10 % copier moves the
  incentive distribution by 0.146 TV relative to the same validator scoring honestly.
- Copy premium depends on concentration: leader stake 19 % → 1.21×; 33 % → 1.47×; 48 % → 2.07×; 57 % → 2.25×
  (their own honest counterfactual). In tandem with the live audit (median top‑1 stake 64.5 %), copying is cheap where the audit says subnets are most concentrated.

**Collusion ring** (4 validators, 4 ring miners, κ = 0.5):

| ring stake `q` | 0.05–0.45 | 0.50 | 0.55+ | 0.70 |
|---|---:|---:|---:|---:|
| ring emission capture | **0** | 0.752 | 1.0 | 1.0 |

- Below κ the ring earns **nothing**: every ring miner's consensus is clipped to 0 (honest stake is the median).
- At κ (0.50) it breaks: capture 0.752; at 0.55 it takes **all** subnet emission.
- κ = 0.35 → flip at q = 0.40. κ = 0.65 is **not** safer: at q = 0.40 the zero bloc already
  collapses consensus for every miner (all incentives 0) and the chain's stake-proportional
  fallback pays the ring exactly its stake share. κ is a two-edged knob.

**Sybil miner split** (identical output, 64 miners):

| copies m | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| operator miner-emission share | 0.101 | 0.174 | 0.288 | **0.394** | 0.472 | 0.500 |
| with validator de‑dup (same copies) | 0.101 | 0.097 | 0.109 | **0.112** | 0.120 | 0.143 |

- Splitting one good miner into 8 UIDs multiplies its miner incentive **×3.9** in this model;
  validators that group identical outputs and split one slot neutralise it (0.112 ≈ single level).

**κ probe** (honest, sparse top‑10/56 validators): raising κ shrinks the set of miners that receive
any consensus — mean miners with consensus 13.6 (κ=0.30) → 9.45 (κ=0.50) → 6.0 (κ=0.70); consensus stays alive.

### Timing

Sieve replays one 256‑neuron Yuma epoch in **~28 ms**, audits all 145 subnets in **~15 s**,
replay-validates all of them in **~7 s** on a single CPU core (Python 3.12, stdlib only).

---

## Reproduce

```bash
git clone <this repo> && cd bittensor-sieve
python3 -m unittest discover -s tests -v      # 21 tests, ~7 s
python3 bench/run_benchmark.py                 # rewrites bench/results.json  (~28 s)
python3 -m sieve validate                      # replay vs chain table
python3 -m sieve audit --netuid 1              # one subnet
python3 -m sieve simulate --scenario all       # stress tests
```

Python ≥ 3.10, standard library only. The optional live adapter needs `pip install bittensor` (tested 11.3.17).

### Snapshot provenance

`data/snapshot_mainnet_9805438.json` (2.0 MB, `sieve.snapshot.v1`) stores per subnet: hyper-parameters
(Kappa, BondsPenalty, BondsMovingAverage, ActivityCutoff, MaxAllowedValidators, MinAllowedWeights,
MaxWeightsLimit, Yuma3On, LiquidAlphaOn, Rho), every permitted validator (uid, hotkey, stake_weight =
alpha_stake + tao_stake × tao_weight, permit, active, last_update, block_at_registration, chain
consensus/incentive/dividends, raw weights, bonds) and the chain values of every neuron with nonzero
emission. Collected read-only from `wss://entrypoint-finney.opentensor.ai:443` (Finney), blocks
9,805,438–9,805,549.

---

## Honest limitations

- **Classic Yuma only.** Sieve implements the classic (non‑Yuma3, non‑liquid‑alpha) epoch. 49 Yuma3
  subnets and 11 single-validator subnets are audited but excluded from dividend validation
  (consensus/incentive still match on 39 of 49 Yuma3 multi-validator subnets).
- **Masks.** The outdated-weight mask and recently-registered bond mask of `run_epoch.rs` are not applied
  (the snapshot lacks per-miner `last_update`).
- **Float64 vs fixed point.** Chain math is fixed-point I32F32/I64F64; Sieve uses float64 →
  ~1e‑5–1e‑3 absolute differences, never exact equality.
- **Clone clusters are a signal, not a verdict.** Equal weights can be honest convergence.
- **The simulations are synthetic.** Every result depends on the declared parameters in
  `sieve/simulate.py` (top‑k, noise σ, temperature, stake shape). They measure the mechanism, not any real subnet.
- **Snapshot is one point in time** (a few minutes, blocks 9,805,438–9,805,491). A validator that re‑set
  weights after its last epoch explains several replay mismatches; re-run `sieve live` for a fresh one.

## Repository map

```
sieve/yuma.py        Yuma Consensus replay (weighted median, clip, ranks, EMA bonds, dividends)
sieve/audit.py       clone clusters, concentration, influence, risk index, replay validation
sieve/simulate.py    copycat / collusion / sybil / kappa stress tests (seeded)
sieve/chain.py       optional live adapter (bittensor SDK, read-only)
sieve/cli.py         python -m sieve validate|audit|simulate|live
bench/run_benchmark.py → bench/results.json
data/                live snapshot (145 subnets, block 9,805,438–9,805,491)
tests/               21 unittest cases
single.html          interactive dashboard (live audit explorer + stress-test playground)
docs/                Sieve_Report.pdf, Sieve_Pitch_Deck.pdf
qa/selftest.py       Playwright QA of single.html (1440 / 390, console errors, overflow)
```

## License

MIT — see [LICENSE](LICENSE).
