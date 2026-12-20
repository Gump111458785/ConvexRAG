"""Additional convex-optimization experiments: m=4 simplex, normalization ablation, and 5-fold stability."""

import argparse
from pathlib import Path

import numpy as np

from .data import write_json
from .evaluate import METRICS, PRIMARY, RECALL, REGULARIZERS, ScoredQuestion
from .evaluate import choose_validation_grid, load_records, metrics, retrieve, write_csv
from .optimizer import HardestEvidenceObjective, Objective, bisection, bisection_hard
from .optimizer import build_pairs, cvxpy_simplex_reference, kkt, projected_gradient
from .optimizer import projected_gradient_simplex, projected_gradient_simplex_backtracking
from .scoring import EPSILON, WORD, bm25, normalize, passage_text


def token_overlap(query, passages):
    """Fraction of unique query terms appearing in each candidate passage."""
    q_terms = set(WORD.findall(query.casefold()))
    if not q_terms:
        return np.zeros(len(passages), dtype=float)
    return np.array([
        len(q_terms & set(WORD.findall(text.casefold()))) / len(q_terms)
        for text in passages
    ], dtype=float)


def zscore_normalize(scores):
    mean = scores.mean(axis=0)
    std = scores.std(axis=0)
    return np.divide(scores - mean, std, out=np.zeros_like(scores), where=std >= EPSILON)


def rank_vector(scores, weights):
    fused = scores @ np.asarray(weights, dtype=float)
    return np.argsort(-fused, kind="stable")


def retrieve_vector(questions, weights):
    return np.array([metrics(q.gold[rank_vector(q.scores, weights)]) for q in questions])


def load_raw_records(selection, cache_path):
    records, manifest, scoring = load_records(selection, cache_path, pilot=False)
    with np.load(cache_path, allow_pickle=False) as cache:
        raw_all = cache["raw"]
        offsets = cache["offsets"]
    raw_by_q = [raw_all[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    return records, raw_by_q, manifest, scoring


def build_four_channel_records(records, raw_by_q):
    """Build m=4 frozen channels: [BM25-full, BM25-title, Token-overlap, Dense(BGE)]."""
    out = []
    for rec, raw in zip(records, raw_by_q):
        titles = [doc["title"] for doc in rec.passages]
        full_texts = [passage_text(doc) for doc in rec.passages]
        bm25_title = bm25(rec.query, titles)
        overlap = token_overlap(rec.query, full_texts)
        mat_raw = np.column_stack([raw[:, 0], bm25_title, overlap, raw[:, 1]])
        mat_norm = normalize(mat_raw)
        out.append(ScoredQuestion(
            rec.id, rec.split, rec.kind, mat_norm, rec.gold, rec.passages, rec.query
        ))
    return out


def run_simplex4(records, raw_by_q, out, seed):
    channels = ["BM25-full", "BM25-title", "Token-overlap", "Dense (BGE)"]
    four = build_four_channel_records(records, raw_by_q)
    train = [q for q in four if q.split == "train"]
    val = [q for q in four if q.split == "validation"]
    holdout = [q for q in four if q.split == "holdout"]

    pairs_full = build_pairs(train)
    pairs_small = build_pairs(train[:100])

    # Validation sweep over REGULARIZERS using 4D simplex PGD
    val_sweep = []
    for reg in REGULARIZERS:
        obj = Objective(pairs_full, reg)
        sol = projected_gradient_simplex_backtracking(obj)
        w = np.asarray(sol.details["weights"], dtype=float)
        val_m = retrieve_vector(val, w).mean(axis=0)
        val_sweep.append({
            "lambda": reg, "objective": sol.objective, "steps": sol.steps,
            "seconds": sol.seconds, "status": sol.status,
            **{f"w_{c}": float(w[i]) for i, c in enumerate(channels)},
            **dict(zip(METRICS, val_m.tolist())),
        })
    chosen = max(val_sweep, key=lambda r: (r[PRIMARY], r[RECALL], -r["lambda"]))
    reg_locked = chosen["lambda"]

    # Solver comparison on locked lambda and interior lambda=0.1
    solver_rows = []
    conv_rows = []
    for label, reg in (("locked", reg_locked), ("interior", 0.1)):
        for size, pairs, inc_cvx in ((1000, pairs_full, False), (100, pairs_small, True)):
            obj = Objective(pairs, reg)
            sol_pgd = projected_gradient_simplex(obj)
            sol_bt = projected_gradient_simplex_backtracking(obj)
            family = {
                "PGD (simplex)": sol_pgd,
                "PGD (simplex+backtracking)": sol_bt,
            }
            if inc_cvx:
                family["CVXPY (4D)"] = cvxpy_simplex_reference(obj)
            ref_sol = family["CVXPY (4D)"] if inc_cvx else sol_bt
            ref_w = np.asarray(ref_sol.details["weights"], dtype=float)
            for name, sol in family.items():
                w = np.asarray(sol.details["weights"], dtype=float)
                res = kkt(obj, w)
                kkt_max = max(res[k] for k in (
                    "stationarity", "complementarity", "dual_feasibility", "equality", "nonnegativity"
                ))
                solver_rows.append({
                    "regime": label, "training_size": size, "lambda": reg, "solver": name,
                    "objective": sol.objective,
                    "objective_gap": sol.objective - ref_sol.objective,
                    "weight_linf_diff": float(np.max(np.abs(w - ref_w))),
                    "steps": sol.steps, "seconds": sol.seconds, "status": sol.status,
                    "kkt_residual": kkt_max,
                    "feasibility_error": max(res["equality"], res["nonnegativity"]),
                    "vector_lipschitz": obj.vector_lipschitz(),
                    **{f"w_{c}": float(w[i]) for i, c in enumerate(channels)},
                })
                if size == 1000 and sol.history:
                    for pt in sol.history:
                        conv_rows.append({
                            "regime": label, "lambda": reg, "solver": name, **pt,
                        })

    # Holdout evaluation for 4-channel methods vs single channels & equal 4-way
    w_locked = np.array([chosen[f"w_{c}"] for c in channels], dtype=float)
    methods_4d = {
        "BM25-full only": np.array([1.0, 0.0, 0.0, 0.0]),
        "BM25-title only": np.array([0.0, 1.0, 0.0, 0.0]),
        "Token-overlap only": np.array([0.0, 0.0, 1.0, 0.0]),
        "Dense (BGE) only": np.array([0.0, 0.0, 0.0, 1.0]),
        "Equal 4-way": np.array([0.25, 0.25, 0.25, 0.25]),
        "Convex-Simplex-4D": w_locked,
    }
    ho_tables = {name: retrieve_vector(holdout, w) for name, w in methods_4d.items()}
    gold_counts = np.array([int(q.gold.sum()) for q in holdout])
    holdout_rows = []
    for name, table in ho_tables.items():
        w = methods_4d[name]
        hop2 = table[gold_counts == 2, 0]
        holdout_rows.append({
            "method": name, "n": len(holdout),
            **{f"w_{c}": float(w[i]) for i, c in enumerate(channels)},
            **dict(zip(METRICS, table.mean(axis=0).tolist())),
            "HOP2_RECALL@6": float(hop2.mean()),
        })

    # Paired bootstrap of Convex-Simplex-4D vs Equal 4-way and Dense-only
    rng = np.random.default_rng(seed + 1)
    boot = rng.integers(0, len(holdout), size=(2000, len(holdout)))
    comparisons = {}
    for base in ("Equal 4-way", "Dense (BGE) only"):
        diff = 100.0 * (ho_tables["Convex-Simplex-4D"] - ho_tables[base])
        comp = {}
        for i, m in enumerate(METRICS):
            lo, hi = np.quantile(diff[:, i][boot].mean(axis=1), [0.025, 0.975])
            comp[m] = {"delta_pp": float(diff[:, i].mean()), "ci95_low_pp": float(lo), "ci95_high_pp": float(hi)}
        comparisons[base] = comp

    write_csv(out / "simplex4_validation_sweep.csv", val_sweep)
    write_csv(out / "simplex4_solver_comparison.csv", solver_rows)
    write_csv(out / "simplex4_convergence.csv", conv_rows)
    write_csv(out / "simplex4_holdout.csv", holdout_rows)
    write_json(out / "simplex4_summary.json", {
        "channels": channels,
        "locked_lambda": reg_locked,
        "locked_weights": dict(zip(channels, w_locked.tolist())),
        "bootstrap_vs_baselines": comparisons,
    })


def run_normalization_ablation(records, raw_by_q, out):
    """Compare Min-Max, Z-Score, and Raw (unnormalized) scores on identical frozen raw cache."""
    schemes = [
        ("Min-Max", normalize),
        ("Z-Score", zscore_normalize),
        ("Raw (unnormalized)", lambda arr: arr.astype(float)),
    ]
    rows = []
    for scheme_name, fn in schemes:
        scaled = [
            ScoredQuestion(r.id, r.split, r.kind, fn(raw), r.gold, r.passages, r.query)
            for r, raw in zip(records, raw_by_q)
        ]
        train = [q for q in scaled if q.split == "train"]
        val = [q for q in scaled if q.split == "validation"]
        holdout = [q for q in scaled if q.split == "holdout"]
        pairs = build_pairs(train)
        # Select lambda on validation
        val_runs = []
        for reg in REGULARIZERS:
            obj = Objective(pairs, reg)
            sol = projected_gradient(obj, initial=0.5)
            vm = retrieve(val, sol.alpha).mean(axis=0)
            val_runs.append((reg, obj, sol, vm))
        reg_best, obj_best, sol_best, vm_best = max(
            val_runs, key=lambda x: (x[3][0], x[3][1], -x[0])
        )
        # Also record interior/fixed lambda=0.1 convergence steps for conditioning comparison
        obj_int = Objective(pairs, 0.1)
        sol_int = projected_gradient(obj_int, initial=0.5)
        ho_pgd = retrieve(holdout, sol_best.alpha).mean(axis=0)
        ho_eq = retrieve(holdout, 0.5).mean(axis=0)
        rows.append({
            "normalization": scheme_name,
            "locked_lambda": reg_best,
            "critical_lambda": obj_best.critical_lambda(),
            "lipschitz_1d_locked": obj_best.lipschitz,
            "lipschitz_1d_reg01": obj_int.lipschitz,
            "alpha_locked": sol_best.alpha,
            "pgd_steps_locked": sol_best.steps,
            "pgd_steps_reg01": sol_int.steps,
            "pgd_status_reg01": sol_int.status,
            "alpha_reg01": sol_int.alpha,
            "val_AllEvidence@6": float(vm_best[0]),
            "holdout_eq_AllEvidence@6": float(ho_eq[0]),
            **{f"holdout_pgd_{m}": float(ho_pgd[i]) for i, m in enumerate(METRICS)},
        })
    write_csv(out / "normalization_ablation.csv", rows)


def run_split_stability_5fold(records, out, seed):
    """5-fold CV on the 1,300 official-train questions + holdout evaluation per fold."""
    pool = [q for q in records if q.split in {"train", "validation"}]
    holdout = [q for q in records if q.split == "holdout"]
    rng = np.random.default_rng(seed + 100)
    perm = rng.permutation(len(pool))
    folds = np.array_split(perm, 5)

    fold_rows = []
    for k in range(5):
        val_idx = set(folds[k].tolist())
        f_val = [pool[i] for i in folds[k]]
        f_train = [pool[i] for i in range(len(pool)) if i not in val_idx]
        pairs = build_pairs(f_train)
        # Pairwise PGD locked on fold val
        pw_cands = []
        for reg in REGULARIZERS:
            obj = Objective(pairs, reg)
            sol = projected_gradient(obj, initial=0.5)
            vm = retrieve(f_val, sol.alpha).mean(axis=0)
            pw_cands.append((reg, obj, sol, vm))
        pw_reg, pw_obj, pw_sol, pw_vm = max(pw_cands, key=lambda x: (x[3][0], x[3][1], -x[0]))
        # Interior pairwise alpha at lambda=0.1
        pw_int_alpha = bisection(Objective(pairs, 0.1)).alpha
        # Hardest-evidence locked on fold val
        hd_cands = []
        for reg in REGULARIZERS:
            hobj = HardestEvidenceObjective(f_train, reg)
            hsol = bisection_hard(hobj)
            vm = retrieve(f_val, hsol.alpha).mean(axis=0)
            hd_cands.append((reg, hobj, hsol, vm))
        hd_reg, hd_obj, hd_sol, hd_vm = max(hd_cands, key=lambda x: (x[3][0], x[3][1], -x[0]))
        # Validation grid on fold val
        grid_a, _ = choose_validation_grid(f_val)
        grid_vm = retrieve(f_val, grid_a).mean(axis=0)
        eq_vm = retrieve(f_val, 0.5).mean(axis=0)

        # Evaluate locked fold models on the 500 official-dev holdout
        ho_pw = retrieve(holdout, pw_sol.alpha).mean(axis=0)[0]
        ho_hd = retrieve(holdout, hd_sol.alpha).mean(axis=0)[0]
        ho_grid = retrieve(holdout, grid_a).mean(axis=0)[0]
        fold_rows.append({
            "fold": k + 1,
            "n_train": len(f_train), "n_val": len(f_val),
            "critical_lambda_pw": pw_obj.critical_lambda(),
            "critical_lambda_hard": hd_obj.critical_lambda(),
            "pw_lambda": pw_reg, "pw_alpha": pw_sol.alpha, "pw_alpha_reg01": pw_int_alpha,
            "hard_lambda": hd_reg, "hard_alpha": hd_sol.alpha,
            "grid_alpha": grid_a,
            "val_eq_AE6": float(eq_vm[0]),
            "val_grid_AE6": float(grid_vm[0]),
            "val_pw_AE6": float(pw_vm[0]),
            "val_hard_AE6": float(hd_vm[0]),
            "holdout_pw_AE6": float(ho_pw),
            "holdout_hard_AE6": float(ho_hd),
            "holdout_grid_AE6": float(ho_grid),
        })

    summary = {}
    for key in (
        "critical_lambda_pw", "critical_lambda_hard", "pw_alpha", "pw_alpha_reg01",
        "hard_alpha", "grid_alpha", "val_eq_AE6", "val_grid_AE6", "val_pw_AE6",
        "val_hard_AE6", "holdout_pw_AE6", "holdout_hard_AE6", "holdout_grid_AE6",
    ):
        vals = np.array([r[key] for r in fold_rows], dtype=float)
        summary[key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}

    write_csv(out / "split_stability_5fold.csv", fold_rows)
    write_json(out / "split_stability_summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records, raw_by_q, manifest, _ = load_raw_records(args.selection, args.scores)
    run_simplex4(records, raw_by_q, args.out, manifest["seed"])
    run_normalization_ablation(records, raw_by_q, args.out)
    run_split_stability_5fold(records, args.out, manifest["seed"])
    print(f"Completed extensions (simplex4, normalization, 5-fold) in {args.out}", flush=True)


if __name__ == "__main__":
    main()
