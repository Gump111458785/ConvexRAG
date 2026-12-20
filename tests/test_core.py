import unittest

import numpy as np

from convexrag.data import wiki_question
from convexrag.evaluate import ScoredQuestion, metrics, rank
from convexrag.optimizer import HardestEvidenceObjective, Objective, bisection, bisection_hard
from convexrag.optimizer import build_pairs, cvxpy_hard_reference, cvxpy_reference
from convexrag.optimizer import cvxpy_simplex_reference, kkt, project_simplex, projected_gradient
from convexrag.optimizer import projected_gradient_backtracking, projected_gradient_simplex
from convexrag.optimizer import projected_gradient_simplex_backtracking, training_grid
from convexrag.scoring import bm25, normalize


class DataAndMetricsTests(unittest.TestCase):
    def test_sentence_labels_are_deduplicated_at_passage_level(self):
        row = {
            "_id": "q", "question": "Which city?",
            "context": '[["A", ["one", "two"]], ["B", ["three"]]]',
            "supporting_facts": '[["A", 0], ["A", 1]]',
        }
        self.assertEqual(wiki_question(row).gold, ("0",))
        row["context"] = '[["A", ["one", "two"]], ["A", ["three"]]]'
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            wiki_question(row)

    def test_bm25_normalization_and_stable_ranking(self):
        self.assertGreater(*bm25("Paris", ["Paris France", "London England"]))
        self.assertTrue(np.array_equal(
            normalize(np.array([[2.0, 4], [2, 8], [2, 5]])), [[0, 0], [0, 1], [0, .25]]
        ))
        row = ScoredQuestion("q", "holdout", "", np.zeros((3, 2)), np.array([False, True, True]), [], "")
        self.assertEqual(rank(row, 0.5).tolist(), [0, 1, 2])
        self.assertEqual(rank(row, None).tolist(), [0, 1, 2])
        values = metrics(row.gold)
        np.testing.assert_allclose(values[:5], [1, 1, 0, 1, .5])
        self.assertGreater(values[-1], 0)
        self.assertLess(values[-1], 1)


def scored(values, labels):
    return ScoredQuestion("q", "train", "", np.array(values), np.array(labels, dtype=bool), [], "")


class OptimizerTests(unittest.TestCase):
    def test_weights_balance_questions_and_skip_empty_pairs(self):
        data = build_pairs([
            scored([[1., 0], [0, 1]], [1, 0]),
            scored([[1., 0], [0, 1], [0, .5]], [1, 0, 0]),
            scored([[1., 0]], [1]),
        ])
        self.assertEqual((data.used, data.skipped), (2, 1))
        np.testing.assert_allclose(data.weights, [.5, .25, .25])

    def test_gradient_and_strong_convexity(self):
        rng = np.random.default_rng(17)
        data = build_pairs([scored(rng.random((7, 2)), [1, 1, 0, 0, 0, 0, 0]) for _ in range(15)])
        objective = Objective(data, .01)
        for alpha in [0., .13, .5, .83, 1.]:
            epsilon = 1e-5
            numeric = (objective.value(alpha + epsilon) - objective.value(alpha - epsilon)) / (2 * epsilon)
            self.assertAlmostEqual(objective.gradient(alpha), numeric, places=8)
            vector = objective.full_gradient([alpha, 1 - alpha])
            self.assertAlmostEqual(objective.gradient(alpha), vector[0] - vector[1], places=12)
        for left, right in rng.uniform(0, 1, (25, 2)):
            bound = (objective.value(left) + objective.value(right)) / 2 - .01 * (left - right)**2 / 4
            self.assertLessEqual(objective.value((left + right) / 2), bound + 1e-14)
        optimum = bisection(objective)
        for initial in (0., .5, 1.):
            got = projected_gradient(objective, initial)
            self.assertEqual(got.status, "converged")
            self.assertLess(abs(got.alpha - optimum.alpha), 5e-5)
            self.assertLess(got.history[-1]["mapping"], 1e-6)
            self.assertTrue(all(a["objective"] >= b["objective"] - 1e-14
                                for a, b in zip(got.history, got.history[1:])))
        self.assertGreaterEqual(training_grid(objective).objective, optimum.objective)
        solver = cvxpy_reference(objective)
        self.assertAlmostEqual(solver.objective, optimum.objective, places=9)

    def test_both_boundary_signs(self):
        for positive, optimum in (([1., 0], 1.), ([0., 1], 0.)):
            objective = Objective(build_pairs([scored([positive, [0., 0]], [1, 0])]), .01)
            self.assertEqual(bisection(objective).alpha, optimum)
            projected = projected_gradient(objective, 1 - optimum)
            self.assertEqual(projected.alpha, optimum)
            residuals = kkt(objective, [optimum, 1 - optimum])
            self.assertEqual(residuals["stationarity"], 0)
            self.assertEqual(residuals["complementarity"], 0)

    def test_simplex_projection_and_backtracking_and_critical_lambda(self):
        rng = np.random.default_rng(42)
        for v in rng.normal(size=(10, 5)):
            w = project_simplex(v)
            self.assertTrue(np.all(w >= -1e-15))
            self.assertAlmostEqual(float(np.sum(w)), 1.0, places=12)
            # Optimality: <w - v, u - w> >= 0 for random feasible u
            u = rng.dirichlet(np.ones(5))
            self.assertGreaterEqual(float(np.dot(w - v, u - w)), -1e-12)
        data = build_pairs([scored(rng.random((7, 2)), [1, 1, 0, 0, 0, 0, 0]) for _ in range(20)])
        obj = Objective(data, 0.1)
        ref = bisection(obj)
        bt = projected_gradient_backtracking(obj, initial=0.0)
        simp = projected_gradient_simplex(obj, initial=[0.0, 1.0])
        self.assertEqual(bt.status, "converged")
        self.assertEqual(simp.status, "converged")
        self.assertLess(abs(bt.alpha - ref.alpha), 5e-5)
        self.assertLess(abs(simp.alpha - ref.alpha), 5e-5)
        # Critical lambda check on a Dense-favored synthetic dataset
        dense_data = build_pairs([scored([[0.2, 0.9], [0.8, 0.1]], [1, 0])])
        crit = Objective(dense_data, 1e-4).critical_lambda()
        self.assertGreater(crit, 0.0)
        self.assertEqual(bisection(Objective(dense_data, crit * 0.5)).alpha, 0.0)
        self.assertGreater(bisection(Objective(dense_data, crit * 1.5)).alpha, 0.0)

    def test_hardest_evidence_matches_cvxpy_epigraph(self):
        rng = np.random.default_rng(99)
        questions = [scored(rng.random((6, 2)), [1, 1, 0, 0, 0, 0]) for _ in range(12)]
        for reg in (1e-4, 0.2):
            hard_obj = HardestEvidenceObjective(questions, reg)
            bis = bisection_hard(hard_obj)
            cvx = cvxpy_hard_reference(hard_obj)
            self.assertAlmostEqual(bis.alpha, cvx.alpha, places=5)
            self.assertAlmostEqual(bis.objective, cvx.objective, places=8)

    def test_four_dim_simplex_matches_cvxpy(self):
        rng = np.random.default_rng(123)
        questions = [scored(rng.random((6, 4)), [1, 1, 0, 0, 0, 0]) for _ in range(15)]
        obj = Objective(build_pairs(questions), 0.05)
        sol_pgd = projected_gradient_simplex(obj)
        sol_bt = projected_gradient_simplex_backtracking(obj)
        sol_cvx = cvxpy_simplex_reference(obj)
        self.assertEqual(sol_pgd.status, "converged")
        self.assertEqual(sol_bt.status, "converged")
        np.testing.assert_allclose(sol_pgd.details["weights"], sol_cvx.details["weights"], atol=1e-4)
        np.testing.assert_allclose(sol_bt.details["weights"], sol_cvx.details["weights"], atol=1e-4)
        self.assertAlmostEqual(sol_bt.objective, sol_cvx.objective, places=8)


if __name__ == "__main__":
    unittest.main()
