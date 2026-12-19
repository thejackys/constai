"""Refit the 160-iteration symbolic equations and their controls."""

from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from study import CONDITIONS, DATA, FACTS, MODELS


def fit(x, y, names, train, seed, block):
    from symtorch import SymbolicModel

    table = dict(zip(map(tuple, x[train]), y))

    def lookup(rows):
        return np.array([table[tuple(row)] for row in rows])

    model = SymbolicModel(lookup, block_name=block)
    params = {
        "niterations": 160,
        "populations": 15,
        "population_size": 33,
        "maxsize": 20,
        "binary_operators": ["+", "-", "*", "/"],
        "unary_operators": [],
        "complexity_of_operators": None,
        "extra_sympy_mappings": None,
        "deterministic": True,
        "parallelism": "serial",
        "random_state": seed,
        "verbosity": 0,
        "progress": False,
    }
    with TemporaryDirectory() as folder:
        reg = model.distill(
            x[train],
            output_dim=0,
            save_path=folder,
            sr_params=params,
            fit_params={"variable_names": list(names)},
        )
        front = reg.equations_
        cost = front.loss / y.var() + 0.01 * front.complexity
        i = cost.idxmin()
        return (
            front.loc[i, "equation"],
            front.loc[i, "complexity"],
            cost[i],
            reg.predict(x, index=i).reshape(-1),
        )


def runs():
    for model, tag in MODELS.items():
        t = pd.read_csv(DATA / f"targets_{tag}.csv")
        for sc, names in FACTS.items():
            for cond in CONDITIONS:
                d = t[(t.scenario == sc) & (t.condition == cond)].sort_values("z_id")
                x = d[list(names)].to_numpy(float)
                train = d.split.to_numpy() == "train"
                test = d.y.to_numpy()[~train]
                for target in ["y", "y_half0", "y_half1", "shuffled"]:
                    shuffle = target == "shuffled"
                    for seed in range(3 if shuffle else 5):
                        y = d["y" if shuffle else target].to_numpy()[train]
                        if shuffle:
                            y = np.random.default_rng(1000 + seed).permutation(y)
                        block = f"{sc}__{cond}__{target}__s{seed}"
                        equation, size, cost, pred = fit(
                            x, y, names, train, 0 if shuffle else seed, block
                        )
                        r2 = (
                            1
                            - ((test - pred[~train]) ** 2).sum()
                            / ((test - test.mean()) ** 2).sum()
                        )
                        yield {
                            "model": model,
                            "scenario": sc,
                            "condition": cond,
                            "target": target,
                            "seed": seed,
                            "equation": equation,
                            "complexity": size,
                            "objective": cost,
                            "test_r2": r2,
                            "predictions": " ".join(f"{v:.6f}" for v in pred),
                        }


if __name__ == "__main__":
    pd.DataFrame(runs()).to_csv(DATA / "symbolic.csv", index=False)
