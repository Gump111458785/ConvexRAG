"""Evaluate locked retrieval methods and run the planned optimization comparisons."""

import argparse
import csv
from dataclasses import dataclass
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform

import numpy as np

from .data import SIZES, atomic_bytes, sha256, write_json
from .optimizer import GRID, HardestEvidenceObjective, Objective, bisection, bisection_hard
from .optimizer import build_pairs, cvxpy_hard_reference, cvxpy_reference, kkt
from .optimizer import projected_gradient, projected_gradient_backtracking
from .optimizer import projected_gradient_simplex, training_grid
from .scoring import normalize, verify_selection

REGULARIZERS = (1e-4, 1e-3, 1e-2, 1e-1)
INITIAL_WEIGHTS = (0.0, 0.5, 1.0)
TRAIN_SIZES = (100, 300, 1000)
RRF_CONSTANT = 60
METRICS = ("AllEvidence@6", "Recall@6", "Recall@1", "Recall@3", "MRR", "nDCG@6")
PRIMARY, RECALL = METRICS[:2]


@dataclass(frozen=True)
class ScoredQuestion:
    id: str
    split: str
    kind: str
    scores: np.ndarray
    gold: np.ndarray
    passages: list
    query: str


def load_records(selection, cache_path, pilot=False):
    questions, manifest = verify_selection(selection)
    if pilot:
        questions = questions[:100]
    with np.load(cache_path, allow_pickle=False) as cache:
        data = {name: cache[name] for name in cache.files}
    scoring = json.loads(data["metadata"].item())
    if scoring["selected_sha256"] != manifest["selected_sha256"] or scoring["pilot_only"] != pilot:
        raise ValueError("score cache does not match the selected split or experiment mode")
    if data["question_ids"].tolist() != [row["id"] for row in questions]:
        raise ValueError("score cache question IDs differ from the manifest")
    if data["splits"].tolist() != [row["split"] for row in questions]:
        raise ValueError("score cache split labels differ from the manifest")
    expected_offsets = np.cumsum([0] + [len(row["passages"]) for row in questions])
    if not np.array_equal(data["offsets"], expected_offsets):
        raise ValueError("score cache question offsets differ from the manifest")
    if any(data[name].shape != (expected_offsets[-1], 2) for name in ("raw", "normalized")):
        raise ValueError("score cache shape differs from the manifest")
    if not np.isfinite(data["raw"]).all():
        raise ValueError("score cache contains non-finite raw values")
    records = []
    for row, start, end in zip(questions, expected_offsets[:-1], expected_offsets[1:]):
        ids = [doc["id"] for doc in row["passages"]]
        if data["passage_ids"][start:end].tolist() != ids:
            raise ValueError(f"score cache passage IDs differ for {row['id']}")
        gold = np.array([doc_id in row["gold"] for doc_id in ids], dtype=bool)
        scores = data["normalized"][start:end]
        if not np.array_equal(gold, data["gold"][start:end]):
            raise ValueError(f"score cache evidence labels differ for {row['id']}")
        if not np.array_equal(scores, normalize(data["raw"][start:end])):
            raise ValueError(f"score cache normalization differs for {row['id']}")
        records.append(ScoredQuestion(
            row["id"], row["split"], row["kind"], scores, gold, row["passages"], row["query"]
        ))
    return records, manifest, scoring


def rank(question, alpha):
    scores = question.scores
    if alpha is None:
        rank_positions = np.argsort(np.argsort(-scores, axis=0, kind="stable"), axis=0) + 1
        fused = np.sum(1 / (RRF_CONSTANT + rank_positions), axis=1)
    else:
        fused = alpha * scores[:, 0] + (1 - alpha) * scores[:, 1]
    return np.argsort(-fused, kind="stable")


def metrics(relevance):
    gold_count = int(np.sum(relevance))
    if not gold_count:
        raise ValueError("metrics require at least one gold evidence passage")
    top6 = int(np.sum(relevance[:6]))
    discounts = 1 / np.log2(np.arange(2, 8))
    return np.array([
        top6 == gold_count, top6 / gold_count, np.sum(relevance[:1]) / gold_count,
        np.sum(relevance[:3]) / gold_count, 1 / (1 + np.flatnonzero(relevance)[0]),
        (relevance[:6] @ discounts[:min(6, len(relevance))]) / discounts[:min(6, gold_count)].sum(),
    ], dtype=float)


def retrieve(questions, alpha):
    return np.array([metrics(question.gold[rank(question, alpha)]) for question in questions])


def choose_validation_grid(questions):
    outcomes = []
    for alpha in GRID:
        all_evidence, recall, *_ = retrieve(questions, alpha).mean(axis=0)
        outcomes.append((float(alpha), float(all_evidence), float(recall)))
    best = max(outcomes, key=lambda row: (row[1], row[2], -round(abs(row[0] - 0.5), 2), -row[0]))
    return best[0], [
        {"alpha": alpha, PRIMARY: all_evidence, RECALL: recall}
        for alpha, all_evidence, recall in outcomes
    ]


def compare_solvers(objective, include_cvxpy, training_size, initial=0.5):
    reference = bisection(objective)
    solvers = {
        "PGD": projected_gradient(objective, initial=initial),
        "PGD (backtracking)": projected_gradient_backtracking(objective, initial=initial),
        "PGD (simplex)": projected_gradient_simplex(objective, initial=[initial, 1.0 - initial]),
        "Bisection": reference,
        "Training grid": training_grid(objective),
    }
    if include_cvxpy:
        solvers["CVXPY"] = cvxpy_reference(objective)
    outcomes = []
    for name, solution in solvers.items():
        weights = np.array([solution.alpha, 1 - solution.alpha])
        residuals = kkt(objective, weights)
        row = {
            "solver": name, "training_size": training_size, "questions_used": objective.pairs.used,
            "questions_skipped": objective.pairs.skipped, "pairs": len(objective.pairs.weights),
            "lambda": objective.reg, "alpha": solution.alpha, "dense_weight": weights[1],
            "objective": solution.objective, "objective_gap": solution.objective - reference.objective,
            "alpha_abs_error": abs(solution.alpha - reference.alpha), "steps": solution.steps,
            "seconds": solution.seconds, "status": solution.status,
            "kkt_residual": max(residuals[key] for key in (
                "stationarity", "complementarity", "dual_feasibility", "equality", "nonnegativity"
            )),
            "feasibility_error": max(residuals["equality"], residuals["nonnegativity"]),
            "residuals": residuals, "details": solution.details,
        }
        outcomes.append(row)
    return solvers, outcomes


def sensitivity(train, validation):
    results, histories = [], []
    for size in TRAIN_SIZES:
        pairs = build_pairs(train[:size])
        for reg in REGULARIZERS:
            objective = Objective(pairs, reg)
            reference = bisection(objective)
            for initial in INITIAL_WEIGHTS:
                solution = projected_gradient(objective, initial=initial)
                validation_values = retrieve(validation, solution.alpha).mean(axis=0)
                results.append({
                    "training_size": size, "questions_used": pairs.used, "lambda": reg,
                    "initial": initial, "alpha": solution.alpha, "objective": solution.objective,
                    "objective_gap": solution.objective - reference.objective, "steps": solution.steps,
                    "seconds": solution.seconds, "mapping": solution.history[-1]["mapping"],
                    "status": solution.status, **dict(zip(METRICS, validation_values.tolist())),
                })
                histories.append(solution.history)
    return results, histories


def stats_summary(holdout, values, seed, draws=2000):
    gold_counts = np.array([int(np.sum(question.gold)) for question in holdout])
    metrics_by_method = []
    for method, table in values.items():
        hop2 = table[gold_counts == 2, 0]
        metrics_by_method.append({
            "method": method, "n": len(holdout),
            **dict(zip(METRICS, table.mean(axis=0).tolist())),
            "HOP2_RECALL@6": float(hop2.mean()) if len(hop2) else None,
            "n_hop2": len(hop2),
        })
    groups = [
        {
            "method": method, "evidence_count": int(count), "n": int(np.sum(gold_counts == count)),
            **dict(zip(METRICS[:2], table[gold_counts == count, :2].mean(axis=0).tolist())),
        }
        for count in np.unique(gold_counts) for method, table in values.items()
    ]
    rng = np.random.default_rng(seed)
    bootstrap = rng.integers(0, len(holdout), size=(draws, len(holdout)))
    n_hop2 = int(np.sum(gold_counts == 2))
    bootstrap_hop2 = rng.integers(0, n_hop2, size=(draws, n_hop2)) if n_hop2 else None
    differences = []
    for baseline in ("Equal fusion", "Validation grid"):
        for method, table in values.items():
            if method == baseline:
                continue
            paired = 100 * (table - values[baseline])
            means = np.column_stack([paired[:, i][bootstrap].mean(axis=1) for i in range(len(METRICS))])
            lower, upper = np.quantile(means, [0.025, 0.975], axis=0)
            values_for_rows = zip(METRICS, paired.mean(axis=0), lower, upper, [len(holdout)] * len(METRICS))
            rows = list(values_for_rows)
            if n_hop2:
                hop2 = paired[gold_counts == 2, 0]
                low, high = np.quantile(hop2[bootstrap_hop2].mean(axis=1), [0.025, 0.975])
                rows.append(("HOP2_RECALL@6", hop2.mean(), low, high, n_hop2))
            differences.extend({
                "baseline": baseline, "method": method, "metric": metric, "n": n, "draws": draws,
                "delta_pp": float(delta), "ci95_low_pp": float(low), "ci95_high_pp": float(high),
            } for metric, delta, low, high, n in rows)
    return metrics_by_method, groups, differences


def details_for_question(question, methods):
    rankings = {}
    for name in ("BM25-only", "Dense-only", "Equal fusion", "Validation grid", "Convex-PGD"):
        ordered = rank(question, methods[name])
        rankings[name] = {
            "gold_ranks": (np.flatnonzero(question.gold[ordered]) + 1).tolist(),
            "top6_ids": [question.passages[i]["id"] for i in ordered[:6]],
        }
    return {
        "id": question.id, "query": question.query, "type": question.kind, "rankings": rankings,
        "gold_passages": [doc for doc, gold in zip(question.passages, question.gold) if gold],
        "candidate_titles": {doc["id"]: doc["title"] for doc in question.passages},
    }


def write_csv(path, rows):
    stream = io.StringIO()
    header = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=header)
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode())


def evaluate(selection, cache, out, pilot=False):
    records, manifest, scoring = load_records(selection, cache, pilot)
    train = [question for question in records if question.split == "train"]
    config = {
        "dataset": manifest["dataset"], "release": manifest["release"], "seed": manifest["seed"],
        "manifest_sha256": sha256(selection / "manifest.json"), "scores_sha256": sha256(cache),
        "scoring": scoring, "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "cvxpy", "clarabel", "matplotlib")},
    }
    if pilot:
        objective = Objective(build_pairs(train), 0.01)
        _, rows = compare_solvers(objective, True, len(train))
        write_json(out / "pilot_diagnostics.json", {"config": config, "solvers": rows})
        return
    validation = [question for question in records if question.split == "validation"]
    holdout = [question for question in records if question.split == "holdout"]
    if (len(train), len(validation), len(holdout)) != tuple(SIZES.values()):
        raise ValueError("the comparison requires the full fixed 1,000/300/500 split")
    grid_alpha, validation_grid = choose_validation_grid(validation)
    sensitivity_rows, histories = sensitivity(train, validation)
    candidates = [
        row for row in sensitivity_rows if row["training_size"] == 1000 and row["initial"] == 0.5
    ]
    chosen = max(candidates, key=lambda row: (row[PRIMARY], row[RECALL], -row["lambda"]))
    reg = chosen["lambda"]
    full = Objective(build_pairs(train), reg)
    small = Objective(build_pairs(train[:100]), reg)
    solutions, full_rows = compare_solvers(full, False, 1000)
    small_solutions, small_rows = compare_solvers(small, True, 100)
    # Interior-solution regime diagnostic (lambda = 0.1) for non-degenerate convergence verification
    interior_reg = 0.1
    interior_full = Objective(full.pairs, interior_reg)
    interior_small = Objective(small.pairs, interior_reg)
    interior_solutions, interior_full_rows = compare_solvers(interior_full, False, 1000, initial=0.0)
    interior_small_solutions, interior_small_rows = compare_solvers(interior_small, True, 100, initial=0.0)
    # RQ4 / E6: Hardest-evidence convex surrogate (F_hard)
    hard_sweep = []
    for candidate_reg in REGULARIZERS:
        hard_obj = HardestEvidenceObjective(train, candidate_reg)
        hard_sol = bisection_hard(hard_obj)
        val_metrics = retrieve(validation, hard_sol.alpha).mean(axis=0)
        hard_sweep.append({
            "lambda": candidate_reg, "alpha": hard_sol.alpha, "objective": hard_sol.objective,
            "steps": hard_sol.steps, "seconds": hard_sol.seconds, "status": hard_sol.status,
            "critical_lambda": hard_obj.critical_lambda(),
            **dict(zip(METRICS, val_metrics.tolist())),
        })
    hard_chosen = max(hard_sweep, key=lambda row: (row[PRIMARY], row[RECALL], -row["lambda"]))
    hard_reg = hard_chosen["lambda"]
    hard_full = HardestEvidenceObjective(train, hard_reg)
    hard_full_sol = bisection_hard(hard_full)
    hard_small_locked = HardestEvidenceObjective(train[:100], hard_reg)
    hard_small_bis = bisection_hard(hard_small_locked)
    hard_small_cvx = cvxpy_hard_reference(hard_small_locked)
    hard_small_int = HardestEvidenceObjective(train[:100], interior_reg)
    hard_small_int_bis = bisection_hard(hard_small_int)
    hard_small_int_cvx = cvxpy_hard_reference(hard_small_int)
    methods = {
        "BM25-only": 1.0, "Dense-only": 0.0, "Equal fusion": 0.5, "RRF": None,
        "Validation grid": grid_alpha, "Convex-PGD": solutions["PGD"].alpha,
        "Convex-bisection": solutions["Bisection"].alpha,
        "Convex-hard": hard_full_sol.alpha,
    }
    write_json(out / "locked_settings.json", {
        "config": config, "lambda": reg, "hard_lambda": hard_reg, "methods": methods,
        "rrf_constant": RRF_CONSTANT,
        "critical_lambda_pairwise": full.critical_lambda(),
        "critical_lambda_hard": hard_full.critical_lambda(),
        "lambda_selection": "validation AllEvidence@6, Recall@6, then smaller lambda",
        "grid_selection": "validation AllEvidence@6, Recall@6, closeness to 0.5, then smaller alpha",
        "bootstrap_draws": 2000,
    })
    values = {name: retrieve(holdout, alpha) for name, alpha in methods.items()}
    summary, groups, differences = stats_summary(holdout, values, manifest["seed"] + 1)
    write_csv(out / "holdout_metrics.csv", [{**row, "alpha": methods[row["method"]]} for row in summary])
    write_csv(out / "holdout_by_evidence_count.csv", groups)
    # Breakdown by question type
    qtypes = sorted(set(question.kind for question in holdout))
    type_rows = []
    for qtype in qtypes:
        mask = np.array([question.kind == qtype for question in holdout], dtype=bool)
        for method, table in values.items():
            type_rows.append({
                "question_type": qtype, "method": method, "n": int(mask.sum()),
                **dict(zip(METRICS, table[mask].mean(axis=0).tolist())),
            })
    write_csv(out / "holdout_by_question_type.csv", type_rows)
    write_csv(out / "paired_bootstrap.csv", differences)
    write_csv(out / "validation_grid.csv", validation_grid)
    write_csv(out / "sensitivity.csv", sensitivity_rows)
    # Surrogate vs validation metric landscape across alpha in [0, 1]
    landscape = []
    for row in validation_grid:
        alpha = row["alpha"]
        landscape.append({
            "alpha": alpha,
            "pairwise_train_loss": full.value(alpha),
            "hard_train_loss": hard_full.value(alpha),
            "val_AllEvidence@6": row[PRIMARY],
            "val_Recall@6": row[RECALL],
        })
    write_csv(out / "surrogate_landscape.csv", landscape)
    # Fine lambda sweep for phase transition visualization
    fine_lambdas = sorted(set(np.geomspace(1e-4, 0.25, 36).tolist() + list(REGULARIZERS)))
    fine_rows = []
    for lam in fine_lambdas:
        obj = Objective(full.pairs, lam)
        sol = bisection(obj)
        fine_rows.append({"lambda": lam, "alpha": sol.alpha, "objective": sol.objective})
    write_csv(out / "lambda_sweep_fine.csv", fine_rows)
    all_solvers = full_rows + small_rows
    write_csv(out / "solver_comparison.csv", [
        {key: value for key, value in row.items() if key not in {"residuals", "details"}}
        for row in all_solvers
    ])
    write_json(out / "solver_details.json", all_solvers)
    interior_solvers_all = interior_full_rows + interior_small_rows
    write_csv(out / "interior_solver_comparison.csv", [
        {key: value for key, value in row.items() if key not in {"residuals", "details"}}
        for row in interior_solvers_all
    ])
    write_json(out / "interior_solver_details.json", interior_solvers_all)
    write_csv(out / "hardest_evidence_sweep.csv", hard_sweep)
    write_json(out / "hardest_evidence.json", {
        "locked_lambda": hard_reg,
        "locked_alpha": hard_full_sol.alpha,
        "critical_lambda_full": hard_full.critical_lambda(),
        "cvxpy_verification_locked_100": {
            "lambda": hard_reg,
            "bisection_alpha": hard_small_bis.alpha,
            "bisection_objective": hard_small_bis.objective,
            "cvxpy_alpha": hard_small_cvx.alpha,
            "cvxpy_objective": hard_small_cvx.objective,
            "alpha_abs_diff": abs(hard_small_bis.alpha - hard_small_cvx.alpha),
            "objective_abs_diff": abs(hard_small_bis.objective - hard_small_cvx.objective),
            "cvxpy_status": hard_small_cvx.status,
            "cvxpy_iters": hard_small_cvx.steps,
            "cvxpy_seconds": hard_small_cvx.seconds,
        },
        "cvxpy_verification_interior_100": {
            "lambda": interior_reg,
            "bisection_alpha": hard_small_int_bis.alpha,
            "bisection_objective": hard_small_int_bis.objective,
            "cvxpy_alpha": hard_small_int_cvx.alpha,
            "cvxpy_objective": hard_small_int_cvx.objective,
            "alpha_abs_diff": abs(hard_small_int_bis.alpha - hard_small_int_cvx.alpha),
            "objective_abs_diff": abs(hard_small_int_bis.objective - hard_small_int_cvx.objective),
            "cvxpy_status": hard_small_int_cvx.status,
            "cvxpy_iters": hard_small_int_cvx.steps,
            "cvxpy_seconds": hard_small_int_cvx.seconds,
        },
    })
    convergence = [{
        "training_size": size, "solver": name, **point,
    } for size, family in ((1000, solutions), (100, small_solutions))
        for name, solution in family.items() for point in solution.history]
    write_csv(out / "convergence.csv", convergence)
    interior_convergence = [{
        "training_size": size, "solver": name, **point,
    } for size, family in ((1000, interior_solutions), (100, interior_small_solutions))
        for name, solution in family.items() for point in solution.history]
    write_csv(out / "interior_convergence.csv", interior_convergence)
    write_csv(out / "sensitivity_convergence.csv", [
        {
            "training_size": row["training_size"], "lambda": row["lambda"],
            "initial": row["initial"], **point,
        }
        for row, history in zip(sensitivity_rows, histories) for point in history
    ])
    per_question = [
        {
            "id": question.id, "type": question.kind, "evidence_count": int(question.gold.sum()),
            "method": name, **dict(zip(METRICS, table[index].tolist())),
        }
        for name, table in values.items() for index, question in enumerate(holdout)
    ]
    write_csv(out / "holdout_per_question.csv", per_question)
    difference = values["Convex-PGD"][:, 0] - values["Equal fusion"][:, 0]
    failures = [
        {
            "pgd_all_evidence_change": direction,
            **details_for_question(holdout[index], methods),
        }
        for direction in (-1, 1) for index in np.flatnonzero(difference == direction)[:3]
    ]
    if not failures:
        failures = [
            details_for_question(holdout[index], methods)
            for index in np.flatnonzero(values["Convex-PGD"][:, 0] == 0)[:3]
        ]
    write_json(out / "rank_cases.json", failures)
    print(f"Evaluated {len(holdout)} holdout questions. Results in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    evaluate(args.selection, args.scores, args.out, pilot=args.pilot)


if __name__ == "__main__":
    main()
