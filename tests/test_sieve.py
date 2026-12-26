"""Unit tests for Sieve (stdlib unittest only):  python3 -m unittest discover -s tests -v"""
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from sieve import audit as A          # noqa: E402
from sieve import simulate as S       # noqa: E402
from sieve import yuma as Y           # noqa: E402

SNAP = os.path.join(REPO, "data", "snapshot_mainnet_9805438.json")


class TestWeightedMedian(unittest.TestCase):
    def test_docs_example(self):
        # Bittensor docs "Yuma consensus (simplified)" table: V1 40 / V2 35 / V3 25
        stake = [0.40, 0.35, 0.25]
        cols = [[0.60, 0.20, 0.10], [0.30, 0.50, 0.20], [0.10, 0.30, 0.70]]
        self.assertAlmostEqual(Y.weighted_median(stake, cols[0], 0.5), 0.20)
        self.assertAlmostEqual(Y.weighted_median(stake, cols[1], 0.5), 0.30)
        self.assertAlmostEqual(Y.weighted_median(stake, cols[2], 0.5), 0.30)

    def test_majority_sets_consensus(self):
        # one validator with > 50% stake fully determines the median
        stake = [0.6, 0.4]
        self.assertAlmostEqual(Y.weighted_median(stake, [0.9, 0.1], 0.5), 0.9)

    def test_zero_block(self):
        stake = [0.3, 0.7]
        self.assertEqual(Y.weighted_median(stake, [0.5, 0.0], 0.5), 0.0)
        # with kappa=0.65 a 30% zero block is not enough: the 0.35 quantile is positive
        self.assertGreaterEqual(Y.weighted_median(stake, [0.5, 0.0], 0.65), 0.0)

    def test_single_supporter(self):
        self.assertAlmostEqual(Y.weighted_median([1.0, 0.0], [0.3, 0.9], 0.5), 0.3)


class TestYumaEpoch(unittest.TestCase):
    def test_all_identical_validators(self):
        n, v, m = 6, 3, 3
        W = [[0.0] * n for _ in range(n)]
        row = {3: 0.5, 4: 0.3, 5: 0.2}
        for i in range(v):
            for j, w in row.items():
                W[i][j] = w * 65535
        stake = [100.0, 100.0, 100.0, 0, 0, 0]
        permit = [True, True, True, False, False, False]
        active = [True] * n
        out = Y.yuma_epoch(stake, W, permit, active)
        self.assertAlmostEqual(out.consensus[3], 0.5, places=6)
        self.assertAlmostEqual(out.consensus[4], 0.3, places=6)
        self.assertAlmostEqual(out.consensus[5], 0.2, places=6)
        # incentive == weights; dividends == stake share
        self.assertAlmostEqual(out.incentive[3], 0.5, places=6)
        self.assertAlmostEqual(out.dividends[0], 1.0 / 3, places=6)
        self.assertAlmostEqual(sum(out.dividends), 1.0, places=9)
        # 50/50 joint normalisation: server + validator emission = 1
        self.assertAlmostEqual(sum(out.server_emission) + sum(out.validator_emission), 1.0, places=9)
        self.assertAlmostEqual(sum(out.server_emission), 0.5, places=9)

    def test_weight_above_consensus_is_clipped(self):
        n, v = 4, 2
        W = [[0.0] * n for _ in range(n)]
        # validator 0 (stake 60%): miner 2 = 1.0 ; validator 1 (stake 40%): miner 2 = 0.2, miner 3 = 0.8
        W[0][2] = 1.0
        W[1][2] = 0.2; W[1][3] = 0.8
        stake = [60.0, 40.0, 0, 0]
        permit = [True, True, False, False]
        out = Y.yuma_epoch(stake, W, permit, [True] * n)
        self.assertAlmostEqual(out.consensus[2], 1.0)   # 60% stake supports 1.0
        self.assertAlmostEqual(out.consensus[3], 0.0)   # only 40% supports >0 -> median 0
        self.assertAlmostEqual(out.clipped[1][3], 0.0)  # clipped to consensus 0
        self.assertLess(out.validator_trust[1], 1.0)   # penalised

    def test_self_weight_removed_except_owner(self):
        n = 3
        W = [[0.0] * n for _ in range(n)]
        W[0][0] = 1.0   # validator 0 weights itself
        stake = [10.0, 0, 0]
        permit = [True, False, False]
        out = Y.yuma_epoch(stake, W, permit, [True] * n)
        self.assertEqual(sum(out.incentive), 0.0)
        out2 = Y.yuma_epoch(stake, W, permit, [True] * n, owner_uid=0)
        self.assertAlmostEqual(out2.incentive[0], 1.0)

    def test_inactive_validator_is_dropped(self):
        n = 3
        W = [[0.0] * n for _ in range(n)]
        W[0][2] = 1.0
        W[1][2] = 1.0
        stake = [10.0, 10.0, 0]
        permit = [True, True, False]
        out = Y.yuma_epoch(stake, W, permit, [True, False, True])  # validator 1 inactive
        self.assertAlmostEqual(out.active_stake[1], 0.0)
        self.assertAlmostEqual(out.dividends[0], 1.0)

    def test_bonds_ema_steady_state(self):
        # constant weights & stakes -> EMA bonds converge to delta -> dividends = stake x trust
        n, v = 4, 2
        W = [[0.0] * n for _ in range(n)]
        W[0][2] = 0.7; W[0][3] = 0.3
        W[1][2] = 0.6; W[1][3] = 0.4
        stake = [70.0, 30.0, 0, 0]
        permit = [True, True, False, False]
        active = [True] * n
        bonds = None
        for _ in range(400):
            out = Y.yuma_epoch(stake, W, permit, active, bonds_prev=bonds, params=Y.YumaParams())
            bonds = out.ema_bonds
        # steady state: dividends_i = s_i * trust_i / sum(s*trust)
        s = [0.7, 0.3, 0.0, 0.0]
        tr = out.validator_trust
        denom = sum(s[i] * tr[i] for i in range(4))
        self.assertAlmostEqual(out.dividends[0], s[0] * tr[0] / denom, places=5)
        self.assertAlmostEqual(out.dividends[1], s[1] * tr[1] / denom, places=5)

    def test_sim_epoch_matches_yuma_epoch(self):
        # same problem in dense (validators+miners) form and compact V x M form
        V, M = 3, 4
        n = V + M
        Wv = [[0.0] * M for _ in range(V)]
        rows = [
            [(0, 50000), (1, 30000), (2, 1000)],
            [(0, 20000), (1, 60000), (3, 5000)],
            [(1, 45000), (2, 40000), (3, 15000)],
        ]
        for i, r in enumerate(rows):
            for j, w in r:
                Wv[i][j] = float(w)
        W = [[0.0] * n for _ in range(n)]
        for i in range(V):
            for j in range(M):
                W[i][V + j] = Wv[i][j]
        stake = [0.5, 0.3, 0.2] + [0.0] * M
        permit = [True] * V + [False] * M
        active = [True] * n
        params = Y.YumaParams()
        dense = Y.yuma_epoch(stake, W, permit, active, params=params)
        comp = S.sim_epoch(stake[:V], Wv, None, params.kappa, params.bonds_penalty, params.alpha)
        for j in range(M):
            self.assertAlmostEqual(dense.incentive[V + j], comp["incentive"][j], places=9)
            self.assertAlmostEqual(dense.consensus[V + j], comp["consensus"][j], places=6)
        for i in range(V):
            self.assertAlmostEqual(dense.dividends[i], comp["dividends"][i], places=9)


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snap = A.load_snapshot(SNAP)
        cls.sub1 = cls.snap["subnets"]["1"]

    def test_snapshot_shape(self):
        self.assertEqual(self.snap["schema"], "sieve.snapshot.v1")
        self.assertEqual(len(self.snap["subnets"]), 145)

    def test_replay_validation_netuid1(self):
        v = A.validate_replay(self.sub1)
        self.assertLess(v["max_abs_consensus"], 2e-3)
        self.assertLess(v["max_abs_incentive"], 2e-3)
        self.assertLess(v["max_abs_dividends"], 2e-3)

    def test_clusters_netuid1(self):
        a = A.audit_subnet(self.sub1, top_influence=1)
        self.assertEqual(a["n_clusters"], 1)
        c = a["clusters"][0]
        self.assertEqual(c["leader"], 252)
        self.assertGreaterEqual(c["size"], 5)
        self.assertEqual(a["nakamoto_50"], 1)

    def test_clone_detection_synthetic(self):
        voting = [
            {"uid": 1, "weights": [(5, 1000), (6, 500)]},
            {"uid": 2, "weights": [(5, 2000), (6, 1000)]},     # same ratios -> clone
            {"uid": 3, "weights": [(5, 1000), (7, 500)]},      # different dest
            {"uid": 4, "weights": [(9, 65535)]},               # single destination
            {"uid": 5, "weights": [(9, 65535)]},               # trivial single-dest pair
        ]
        stake = {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.05, 5: 0.05}
        cc = A.clone_clusters(voting, stake, 0.7)
        self.assertEqual(cc["n_clusters"], 1)
        self.assertEqual(cc["clusters"][0]["leader"], 2)
        self.assertEqual(cc["clusters"][0]["followers"], [1])
        self.assertEqual(cc["n_trivial"], 1)

    def test_cosine_and_same_vector(self):
        a = {1: 10.0, 2: 20.0}
        self.assertAlmostEqual(A.cosine(a, {1: 5.0, 2: 10.0}), 1.0)
        self.assertTrue(A.same_weight_vector(a, {1: 1.0, 2: 2.0}))
        self.assertFalse(A.same_weight_vector(a, {1: 1.0, 2: 3.0}))

    def test_audit_snapshot_aggregate(self):
        res = A.audit_snapshot(self.snap, top_influence=0)
        agg = res["aggregate"]
        self.assertEqual(agg["n_subnets"], 145)
        self.assertEqual(agg["n_subnets_with_weights"], 143)
        self.assertGreater(agg["n_clone_clusters"], 50)
        self.assertGreater(agg["n_sole_decider_subnets"], 50)


class TestSimulate(unittest.TestCase):
    def test_deterministic(self):
        r1 = S.run_copycat(0.05, seed=20261226, epochs=12, burn=6)
        r2 = S.run_copycat(0.05, seed=20261226, epochs=12, burn=6)
        self.assertEqual(r1, r2)

    def test_copycat_matches_leader_yield(self):
        r = S.run_copycat(0.05, seed=20261226, epochs=24, burn=12)
        self.assertAlmostEqual(r["copier_yield_vs_leader"], 1.0, places=2)
        self.assertGreater(r["copier_yield_vs_honest_avg"], 1.2)

    def test_collusion_phase(self):
        low = S.run_collusion(0.2, kappa=0.5, epochs=14, burn=7)
        high = S.run_collusion(0.7, kappa=0.5, epochs=14, burn=7)
        self.assertEqual(low["ring_total_emission_capture"], 0.0)
        self.assertGreater(high["ring_total_emission_capture"], 0.99)

    def test_sybil_grows_and_dedup_mitigates(self):
        one = S.run_sybil(1, epochs=14, burn=7)
        eight = S.run_sybil(8, epochs=14, burn=7)
        dedup = S.run_sybil(8, epochs=14, burn=7, dedup=True)
        self.assertGreater(eight["operator_miner_emission_share"], 2.0 * one["operator_miner_emission_share"])
        self.assertLess(dedup["operator_miner_emission_share"], eight["operator_miner_emission_share"])

    def test_total_variation(self):
        self.assertAlmostEqual(Y.total_variation([1, 0], [0, 1]), 1.0)
        self.assertAlmostEqual(Y.total_variation([0.5, 0.5], [0.5, 0.5]), 0.0)


if __name__ == "__main__":
    unittest.main()
