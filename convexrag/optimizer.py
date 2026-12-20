"""Question-balanced logistic ranking loss and constrained solvers."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class PairData:
    differences: np.ndarray
    weights: np.ndarray
    used: int
    skipped: int


def build_pairs(questions):
    differences, weights = [], []
    skipped = 0
    for question in questions:
        positive = question.scores[question.gold]
        negative = question.scores[~question.gold]
        if not len(positive) or not len(negative):
            skipped += 1
            continue
        m = question.scores.shape[1]
        pairs = (positive[:, None] - negative[None, :]).reshape(-1, m)
        differences.append(pairs)
        weights.append(np.full(len(pairs), 1.0 / len(pairs)))
    used = len(differences)
    if not used:
        raise ValueError("no valid training questions with positive and negative passages")
    return PairData(np.concatenate(differences), np.concatenate(weights) / used, used, skipped)


@dataclass
class Objective:
    pairs: PairData
    reg: float
    offset: np.ndarray = field(init=False)
    direction: np.ndarray = field(init=False)
    lipschitz: float = field(init=False)

    def __post_init__(self):
        if not np.isfinite(self.reg) or self.reg <= 0:
            raise ValueError("regularization must be positive and finite")
        diff = self.pairs.differences
        self.offset = diff[:, 1]
        self.direction = diff[:, 0] - self.offset
        self.lipschitz = float(
            2 * self.reg + 0.25 * np.sum(self.pairs.weights * self.direction**2)
        )

    def value(self, alpha):
        margin = self.offset + alpha * self.direction
        return float(
            np.sum(self.pairs.weights * np.logaddexp(0, -margin))
            + self.reg / 2 * (alpha**2 + (1 - alpha)**2)
        )

    def gradient(self, alpha):
        margin = self.offset + alpha * self.direction
        sigmoid_negative = np.exp(-np.logaddexp(0, margin))
        return float(
            -np.sum(self.pairs.weights * sigmoid_negative * self.direction)
            + self.reg * (2 * alpha - 1)
        )

    def critical_lambda(self):
        """Threshold lambda_crit where g'(0) = 0; alpha*=0 iff reg <= lambda_crit."""
        sigmoid_negative = np.exp(-np.logaddexp(0, self.offset))
        return float(-np.sum(self.pairs.weights * sigmoid_negative * self.direction))

    def full_gradient(self, weights):
        weights = np.asarray(weights, dtype=float)
        margin = np.sum(self.pairs.differences * weights, axis=1)
        sigmoid_negative = np.exp(-np.logaddexp(0, margin))
        return (
            -np.sum(
                (self.pairs.weights * sigmoid_negative)[:, None] * self.pairs.differences, axis=0
            )
            + self.reg * weights
        )

    def vector_lipschitz(self):
        """Upper bound on the gradient Lipschitz constant in R^m."""
        sq_norms = np.sum(self.pairs.differences**2, axis=1)
        return float(self.reg + 0.25 * np.sum(self.pairs.weights * sq_norms))

    def vector_value(self, weights):
        weights = np.asarray(weights, dtype=float)
        margin = self.pairs.differences @ weights
        return float(
            np.sum(self.pairs.weights * np.logaddexp(0, -margin))
            + 0.5 * self.reg * np.dot(weights, weights)
        )


def project_simplex(vector):
    """Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1} (Duchi et al., 2008)."""
    v = np.asarray(vector, dtype=float)
    if v.ndim != 1 or len(v) == 0:
        raise ValueError("simplex projection requires a non-empty 1D vector")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


@dataclass
class Solution:
    alpha: float
    objective: float
    steps: int
    seconds: float
    status: str
    history: list = field(default_factory=list)
    details: dict = field(default_factory=dict)


def projected_gradient(objective, initial=0.5, tolerance=1e-6, max_steps=10_000):
    if not 0 <= initial <= 1:
        raise ValueError("initial alpha must lie in [0, 1]")
    start = perf_counter()
    alpha = float(initial)
    history = []
    status = "max_steps"
    for step in range(max_steps + 1):
        value = objective.value(alpha)
        next_alpha = float(np.clip(alpha - objective.gradient(alpha) / objective.lipschitz, 0, 1))
        mapping = objective.lipschitz * (alpha - next_alpha)
        history.append({
            "step": step, "alpha": alpha, "objective": value,
            "seconds": perf_counter() - start, "mapping": abs(mapping),
        })
        if abs(mapping) <= tolerance:
            status = "converged"
            break
        if step < max_steps:
            alpha = next_alpha
    return Solution(alpha, value, step, perf_counter() - start, status, history, {
        "tolerance": tolerance, "lipschitz_upper_bound": objective.lipschitz,
    })


def projected_gradient_backtracking(
    objective, initial=0.5, tolerance=1e-6, max_steps=10_000,
    initial_step=None, beta=0.5,
):
    """Projected gradient descent with Armijo-type sufficient decrease backtracking."""
    if not 0 <= initial <= 1:
        raise ValueError("initial alpha must lie in [0, 1]")
    start = perf_counter()
    alpha = float(initial)
    step_size = float(initial_step) if initial_step is not None else 4.0 / objective.lipschitz
    history = []
    status = "max_steps"
    backtracks = 0
    for step in range(max_steps + 1):
        value = objective.value(alpha)
        grad = objective.gradient(alpha)
        # Check canonical gradient mapping at 1/L for identical stopping criterion
        ref_next = float(np.clip(alpha - grad / objective.lipschitz, 0, 1))
        mapping = objective.lipschitz * (alpha - ref_next)
        history.append({
            "step": step, "alpha": alpha, "objective": value,
            "seconds": perf_counter() - start, "mapping": abs(mapping),
            "step_size": step_size,
        })
        if abs(mapping) <= tolerance:
            status = "converged"
            break
        if step < max_steps:
            eta = step_size
            while True:
                cand = float(np.clip(alpha - eta * grad, 0, 1))
                diff = cand - alpha
                cand_val = objective.value(cand)
                if cand_val <= value + grad * diff + (diff * diff) / (2.0 * eta) + 1e-15:
                    break
                eta *= beta
                backtracks += 1
                if eta < 1e-12:
                    break
            alpha = cand
    return Solution(alpha, value, step, perf_counter() - start, status, history, {
        "tolerance": tolerance, "lipschitz_upper_bound": objective.lipschitz,
        "initial_step": step_size, "beta": beta, "backtracks": backtracks,
    })


def projected_gradient_simplex(objective, initial=None, tolerance=1e-6, max_steps=10_000):
    """General m-dimensional PGD using sorting-based Euclidean simplex projection."""
    m = objective.pairs.differences.shape[1]
    weights = np.full(m, 1.0 / m) if initial is None else np.asarray(initial, dtype=float).copy()
    if weights.shape != (m,) or np.any(weights < -1e-12) or abs(np.sum(weights) - 1.0) > 1e-9:
        raise ValueError("initial weights must lie in the probability simplex")
    weights = project_simplex(weights)
    lip = objective.vector_lipschitz()
    start = perf_counter()
    history = []
    status = "max_steps"
    for step in range(max_steps + 1):
        margin = objective.pairs.differences @ weights
        value = float(
            np.sum(objective.pairs.weights * np.logaddexp(0, -margin))
            + 0.5 * objective.reg * np.dot(weights, weights)
        )
        grad = objective.full_gradient(weights)
        next_weights = project_simplex(weights - grad / lip)
        mapping = float(lip * np.linalg.norm(weights - next_weights))
        history.append({
            "step": step, "alpha": float(weights[0]), "objective": value,
            "seconds": perf_counter() - start, "mapping": mapping,
        })
        if mapping <= tolerance:
            status = "converged"
            break
        if step < max_steps:
            weights = next_weights
    return Solution(float(weights[0]), value, step, perf_counter() - start, status, history, {
        "tolerance": tolerance, "vector_lipschitz": lip, "weights": weights.tolist(),
    })


def projected_gradient_simplex_backtracking(
    objective, initial=None, tolerance=1e-6, max_steps=10_000,
    initial_step=None, beta=0.5,
):
    """General m-dimensional simplex PGD with Armijo backtracking line search."""
    m = objective.pairs.differences.shape[1]
    weights = np.full(m, 1.0 / m) if initial is None else np.asarray(initial, dtype=float).copy()
    if weights.shape != (m,) or np.any(weights < -1e-12) or abs(np.sum(weights) - 1.0) > 1e-9:
        raise ValueError("initial weights must lie in the probability simplex")
    weights = project_simplex(weights)
    lip = objective.vector_lipschitz()
    step_size = float(initial_step) if initial_step is not None else 4.0 / lip
    start = perf_counter()
    history = []
    status = "max_steps"
    backtracks = 0
    for step in range(max_steps + 1):
        value = objective.vector_value(weights)
        grad = objective.full_gradient(weights)
        ref_next = project_simplex(weights - grad / lip)
        mapping = float(lip * np.linalg.norm(weights - ref_next))
        history.append({
            "step": step, "alpha": float(weights[0]), "objective": value,
            "seconds": perf_counter() - start, "mapping": mapping,
        })
        if mapping <= tolerance:
            status = "converged"
            break
        if step < max_steps:
            eta = step_size
            while True:
                cand = project_simplex(weights - eta * grad)
                diff = cand - weights
                cand_val = objective.vector_value(cand)
                if cand_val <= value + float(np.dot(grad, diff)) + float(np.dot(diff, diff)) / (2.0 * eta) + 1e-15:
                    break
                eta *= beta
                backtracks += 1
                if eta < 1e-12:
                    break
            weights = cand
    return Solution(float(weights[0]), value, step, perf_counter() - start, status, history, {
        "tolerance": tolerance, "vector_lipschitz": lip, "weights": weights.tolist(),
        "initial_step": step_size, "beta": beta, "backtracks": backtracks,
    })


def cvxpy_simplex_reference(objective, tolerance=1e-10):
    """General m-dimensional CVXPY/CLARABEL reference solver over Delta_m."""
    import cvxpy as cp

    start = perf_counter()
    m = objective.pairs.differences.shape[1]
    weights = cp.Variable(m)
    pairs = objective.pairs
    loss = pairs.weights @ cp.logistic(-pairs.differences @ weights)
    constraints = [weights >= 0, cp.sum(weights) == 1]
    problem = cp.Problem(cp.Minimize(loss + objective.reg / 2 * cp.sum_squares(weights)), constraints)
    problem.solve(
        solver="CLARABEL", tol_gap_abs=tolerance, tol_gap_rel=tolerance, tol_feas=tolerance
    )
    elapsed = perf_counter() - start
    if problem.status not in {"optimal", "optimal_inaccurate"} or weights.value is None:
        raise RuntimeError(f"CVXPY simplex reference failed with status {problem.status}")
    raw = np.asarray(weights.value, dtype=float)
    proj = project_simplex(raw)
    return Solution(
        float(proj[0]), objective.vector_value(proj), problem.solver_stats.num_iters, elapsed,
        problem.status,
        details={
            "solver": problem.solver_stats.solver_name, "tolerance": tolerance,
            "raw_weights": raw.tolist(), "weights": proj.tolist(),
            "solver_objective": float(problem.value),
            "raw_kkt": kkt(objective, raw, constraints[1].dual_value, constraints[0].dual_value),
            "solve_seconds": problem.solver_stats.solve_time,
        },
    )


def bisection(objective, tolerance=1e-12):
    start = perf_counter()
    left, right = 0.0, 1.0
    if objective.gradient(left) >= 0:
        bounds_solution = (left, "left_endpoint")
    elif objective.gradient(right) <= 0:
        bounds_solution = (right, "right_endpoint")
    else:
        bounds_solution = None
    if bounds_solution is not None:
        alpha, status = bounds_solution
        value = objective.value(alpha)
        elapsed = perf_counter() - start
        point = {"step": 0, "alpha": alpha, "objective": value, "seconds": elapsed}
        return Solution(alpha, value, 0, elapsed, status, [point])
    history = []
    while right - left > tolerance:
        alpha = (left + right) / 2
        history.append({
            "step": len(history) + 1, "alpha": alpha,
            "objective": objective.value(alpha), "seconds": perf_counter() - start,
        })
        if objective.gradient(alpha) <= 0:
            left = alpha
        else:
            right = alpha
    alpha = (left + right) / 2
    value = objective.value(alpha)
    history.append({
        "step": len(history) + 1, "alpha": alpha,
        "objective": value, "seconds": perf_counter() - start,
    })
    return Solution(alpha, value, len(history) - 1, perf_counter() - start, "interior", history)


GRID = np.arange(101) / 100


def training_grid(objective):
    start = perf_counter()
    values = [objective.value(alpha) for alpha in GRID]
    best = int(np.argmin(values))
    return Solution(float(GRID[best]), values[best], len(GRID), perf_counter() - start, "enumerated")


def cvxpy_reference(objective, tolerance=1e-10):
    import cvxpy as cp

    start = perf_counter()
    weights = cp.Variable(2)
    pairs = objective.pairs
    loss = pairs.weights @ cp.logistic(-pairs.differences @ weights)
    constraints = [weights >= 0, cp.sum(weights) == 1]
    problem = cp.Problem(cp.Minimize(loss + objective.reg / 2 * cp.sum_squares(weights)), constraints)
    problem.solve(
        solver="CLARABEL", tol_gap_abs=tolerance, tol_gap_rel=tolerance, tol_feas=tolerance
    )
    elapsed = perf_counter() - start
    if problem.status not in {"optimal", "optimal_inaccurate"} or weights.value is None:
        raise RuntimeError(f"CVXPY reference failed with status {problem.status}")
    raw = np.asarray(weights.value, dtype=float)
    alpha = float(np.clip(raw[0], 0, 1))
    return Solution(
        alpha, objective.value(alpha), problem.solver_stats.num_iters, elapsed, problem.status,
        details={
            "solver": problem.solver_stats.solver_name, "tolerance": tolerance,
            "raw_weights": raw.tolist(), "solver_objective": float(problem.value),
            "raw_kkt": kkt(objective, raw, constraints[1].dual_value, constraints[0].dual_value),
            "solve_seconds": problem.solver_stats.solve_time,
        },
    )


def kkt(objective, weights, nu=None, mu=None):
    weights = np.asarray(weights, dtype=float)
    gradient = objective.full_gradient(weights)
    if nu is None:
        nu = -float(np.mean(gradient[weights > 1e-10]))
    if mu is None:
        mu = np.maximum(gradient + nu, 0)
    return {
        "equality": float(abs(np.sum(weights) - 1)),
        "nonnegativity": float(max(0, -np.min(weights))),
        "dual_feasibility": float(max(0, -np.min(mu))),
        "stationarity": float(np.max(np.abs(gradient + nu - mu))),
        "complementarity": float(np.max(np.abs(mu * weights))),
        "nu": float(nu),
        "mu": np.asarray(mu).tolist(),
    }


@dataclass
class HardestEvidenceObjective:
    """Nonsmooth strongly convex hardest-evidence surrogate F_hard (RQ4 / E6)."""

    groups: list
    reg: float
    used: int = field(init=False)
    skipped: int = field(init=False)

    def __init__(self, questions, reg):
        if not np.isfinite(reg) or reg <= 0:
            raise ValueError("regularization must be positive and finite")
        self.reg = float(reg)
        self.groups = []
        skipped = 0
        for question in questions:
            positive = question.scores[question.gold]
            negative = question.scores[~question.gold]
            if not len(positive) or not len(negative):
                skipped += 1
                continue
            # Shape: (P_q, N_q, 2)
            diff = positive[:, None, :] - negative[None, :, :]
            offset = diff[:, :, 1]
            direction = diff[:, :, 0] - offset
            self.groups.append((diff, offset, direction))
        self.used = len(self.groups)
        self.skipped = skipped
        if not self.used:
            raise ValueError("no valid training questions for hardest-evidence objective")

    def value(self, alpha):
        total = 0.0
        for _, offset, direction in self.groups:
            margin = offset + alpha * direction
            per_pos = np.mean(np.logaddexp(0.0, -margin), axis=1)
            total += float(np.max(per_pos))
        return total / self.used + 0.5 * self.reg * (alpha**2 + (1.0 - alpha)**2)

    def subdifferential(self, alpha, tie_tol=1e-12):
        """Return (left_derivative, right_derivative) of 1D g_hard(alpha)."""
        left_sum = 0.0
        right_sum = 0.0
        for _, offset, direction in self.groups:
            margin = offset + alpha * direction
            per_pos = np.mean(np.logaddexp(0.0, -margin), axis=1)
            max_val = float(np.max(per_pos))
            active = np.flatnonzero(per_pos >= max_val - tie_tol)
            sig_neg = np.exp(-np.logaddexp(0.0, margin[active]))
            grads = -np.mean(sig_neg * direction[active], axis=1)
            left_sum += float(np.min(grads))
            right_sum += float(np.max(grads))
        reg_grad = self.reg * (2.0 * alpha - 1.0)
        return (left_sum / self.used + reg_grad, right_sum / self.used + reg_grad)

    def critical_lambda(self):
        """Threshold lambda_crit where right subderivative at 0 equals 0."""
        _, right_at_zero = self.subdifferential(0.0)
        return float(right_at_zero + self.reg)


def bisection_hard(objective, tolerance=1e-12):
    """Exact 1D subdifferential bisection for strongly convex F_hard(alpha)."""
    start = perf_counter()
    left, right = 0.0, 1.0
    _, right_0 = objective.subdifferential(left)
    left_1, _ = objective.subdifferential(right)
    if right_0 >= 0.0:
        val = objective.value(left)
        elapsed = perf_counter() - start
        return Solution(left, val, 0, elapsed, "left_endpoint", [
            {"step": 0, "alpha": left, "objective": val, "seconds": elapsed}
        ])
    if left_1 <= 0.0:
        val = objective.value(right)
        elapsed = perf_counter() - start
        return Solution(right, val, 0, elapsed, "right_endpoint", [
            {"step": 0, "alpha": right, "objective": val, "seconds": elapsed}
        ])
    history = []
    while right - left > tolerance:
        mid = 0.5 * (left + right)
        g_left, g_right = objective.subdifferential(mid)
        history.append({
            "step": len(history) + 1, "alpha": mid,
            "objective": objective.value(mid), "seconds": perf_counter() - start,
        })
        if g_left <= 0.0 <= g_right:
            left = right = mid
            break
        if g_right < 0.0:
            left = mid
        else:
            right = mid
    alpha = 0.5 * (left + right)
    val = objective.value(alpha)
    history.append({
        "step": len(history) + 1, "alpha": alpha,
        "objective": val, "seconds": perf_counter() - start,
    })
    return Solution(alpha, val, len(history) - 1, perf_counter() - start, "interior", history)


def cvxpy_hard_reference(objective, tolerance=1e-10):
    """Epigraph CVXPY/CLARABEL reference solver for F_hard(w)."""
    import cvxpy as cp

    start = perf_counter()
    weights = cp.Variable(2)
    epigraph = cp.Variable(objective.used)
    constraints = [weights >= 0, cp.sum(weights) == 1]
    for q_idx, (diff, _, _) in enumerate(objective.groups):
        n_pos, n_neg, _ = diff.shape
        for p_idx in range(n_pos):
            constraints.append(
                cp.sum(cp.logistic(-diff[p_idx] @ weights)) / n_neg <= epigraph[q_idx]
            )
    problem = cp.Problem(
        cp.Minimize(cp.sum(epigraph) / objective.used + 0.5 * objective.reg * cp.sum_squares(weights)),
        constraints,
    )
    problem.solve(
        solver="CLARABEL", tol_gap_abs=tolerance, tol_gap_rel=tolerance, tol_feas=tolerance
    )
    elapsed = perf_counter() - start
    if problem.status not in {"optimal", "optimal_inaccurate"} or weights.value is None:
        raise RuntimeError(f"CVXPY hard reference failed with status {problem.status}")
    raw = np.asarray(weights.value, dtype=float)
    alpha = float(np.clip(raw[0], 0.0, 1.0))
    return Solution(
        alpha, objective.value(alpha), problem.solver_stats.num_iters, elapsed, problem.status,
        details={
            "solver": problem.solver_stats.solver_name, "tolerance": tolerance,
            "raw_weights": raw.tolist(), "solver_objective": float(problem.value),
            "solve_seconds": problem.solver_stats.solve_time,
        },
    )
