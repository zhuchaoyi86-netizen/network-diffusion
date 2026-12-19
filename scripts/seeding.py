"""Paired SIS simulations on the same graph with common transition draws."""
from pathlib import Path
import csv
import numpy as np
from . import sis

OUT = Path(__file__).resolve().parents[1] / "results" / "seeding"
BETAS = (.03, .04, .06, .10, .20)
REPS = 100


def select(degree, size, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(degree))
    ranked = order[np.argsort(degree[order], kind="stable")]
    return {"uniform": order[:size], "hub": ranked[-size:], "leaf": ranked[:size]}


def save(name, records):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def run():
    edges, n = sis.load_real_lcc()
    degree = np.bincount(edges.ravel(), minlength=n)
    records, summary = [], []
    for beta in BETAS:
        groups = {}
        for rep in range(REPS):
            seed = sis.SEED + 1000000 + round(beta * 100) * 1000 + rep * 2
            for strategy, nodes in select(degree, sis.I0, seed).items():
                counts, extinct = sis.sis_run(n, edges, beta, .2, sis.I0,
                                             200, seed + 1, initial=nodes)
                row = dict(beta=beta, strategy=strategy, rep=rep, selection_seed=seed,
                           transition_seed=seed + 1, degree_mean=degree[nodes].mean(),
                           active_t10=counts[10] / n, final=counts[-50:].mean() / n,
                           extinct=int(extinct >= 0))
                groups.setdefault(strategy, []).append(row)
                records.append(row)
        for strategy, rows in groups.items():
            result = dict(beta=beta, strategy=strategy, repetitions=REPS)
            for metric in ("degree_mean", "active_t10", "final", "extinct"):
                values = np.array([r[metric] for r in rows])
                result[metric] = round(float(values.mean()), 7)
                if metric == "final":
                    delta = values - [r[metric] for r in groups["uniform"]]
                    result["difference"] = round(float(delta.mean()), 7)
                    result["paired_mcse"] = round(float(delta.std(ddof=1) / np.sqrt(REPS)), 7)
            summary.append(result)
    save("runs.csv", records)
    save("summary.csv", summary)


if __name__ == "__main__":
    run()
