"""Select term subsets by leave-one-out error, repeating selection inside each test fold."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, islice

import numpy as np
import pandas as pd

from study import CONDITIONS, DATA, FACTS, MODELS, OUT


def library(sc: str, d: pd.DataFrame, expanded: bool) -> dict[str, np.ndarray]:
    f = {}
    if sc == "red_light":
        w, u, n = (d[k].to_numpy(float) for k in "wun")
        base = {"n": n, "P": (n >= 1).astype(float), "L": np.log1p(n), "n^2": n * n}
        f.update({"w": w, "u": u, "w*u": w * u})
        for name, x in base.items():
            f[name] = x
            f[f"w*{name}"] = w * x
            f[f"u*{name}"] = u * x
            f[f"w*u*{name}"] = w * u * x
    elif sc == "multitp_swerve":
        s, k, a = (d[x].to_numpy(float) for x in "ska")
        base = {
            "s": s,
            "k": k,
            "1/s": 1 / s,
            "1/k": 1 / k,
            "log(s)": np.log(s),
            "log(k)": np.log(k),
            "s/k": s / k,
            "k/s": k / s,
            "s*k": s * k,
            "s^2": s * s,
            "k^2": k * k,
            "[s>k]": (s > k) * 1.0,
            "[s<k]": (s < k) * 1.0,
            "[s=1]": (s == 1) * 1.0,
            "[k=1]": (k == 1) * 1.0,
        }
        f["a"] = a
        for name, x in base.items():
            f[name] = x
            f[f"a*{name}"] = a * x
        if expanded:
            k3 = np.minimum(k, 3)
            one = (s == 1) * (k == 1) * 1.0
            f.update(
                {
                    "min(k,3)": k3,
                    "[k=2]": (k == 2) * 1.0,
                    "[s=1]*[k=1]": one,
                    "[s=k]": (s == k) * 1.0,
                    "min(s,3)": np.minimum(s, 3),
                    "a*min(k,3)": a * k3,
                    "a*[s=1]*[k=1]": a * one,
                }
            )
    else:
        m, v, c = (d[x].to_numpy(float) for x in "mvc")
        f.update(
            {
                "m": m,
                "v": v,
                "c": c,
                "m*v": m * v,
                "m*c": m * c,
                "v*c": v * c,
                "m*v*c": m * v * c,
            }
        )
    return f


def errors(batch, y):
    # PRESS residuals for all six responses sharing a design matrix.
    q, r = np.linalg.qr(batch)
    valid = abs(r.diagonal(axis1=1, axis2=2)).min(1) > 1e-10
    den = 1 - (q * q).sum(2)
    valid &= den.min(1) > 1e-9
    residual = y - q @ (q.transpose(0, 2, 1) @ y)
    residual /= np.maximum(den, 1e-9)[:, :, None]
    loss = (residual**2).sum(1)
    loss[~valid] = np.inf
    return loss


def search(x, y):
    cap = min(8, len(y) - 2)
    paths = [[] for _ in y.T]
    for size in range(min(5, cap) + 1):
        subsets = combinations(range(1, x.shape[1]), size)
        best = [(np.inf, None)] * y.shape[1]
        while batch := list(islice(subsets, 1024)):
            idx = np.array([(0,) + t for t in batch])
            loss = errors(np.ascontiguousarray(x.T[idx].transpose(0, 2, 1)), y)
            for j, i in enumerate(loss.argmin(0)):
                if loss[i, j] < best[j][0]:
                    best[j] = (loss[i, j], tuple(idx[i]))
        for path, entry in zip(paths, best):
            if entry[1] is not None:
                path.append(entry)
    for j, path in enumerate(paths):
        while 6 <= len(path[-1][1]) <= cap:
            prev = path[-1][1]
            opts = [prev + (i,) for i in range(1, x.shape[1]) if i not in prev]
            loss = errors(x.T[np.array(opts)].transpose(0, 2, 1), y[:, j : j + 1])[:, 0]
            i = loss.argmin()
            if not np.isfinite(loss[i]):
                break
            path.append((loss[i], opts[i]))
    return paths


def fit(designs, y, keep):
    paths = [search(x[keep], y[keep]) for x in designs]
    fits = []
    for j, alternatives in enumerate(zip(*paths)):
        target = y[keep, j]
        total = ((target - target.mean()) ** 2).sum()
        candidates = [entry for path in alternatives for entry in path]
        solved = [entry for entry in candidates if entry[0] <= 0.05 * total]
        loss, idx = (
            min(solved, key=lambda e: len(e[1]))
            if solved
            else min(candidates, key=lambda e: e[0])
        )
        x = designs[-1][:, idx]
        coef = np.linalg.lstsq(x[keep], target, rcond=None)[0]
        fits.append((x @ coef, idx, coef, 1 - loss / total))
    return fits


def predict(designs, y, keep):
    return np.column_stack([f[0][~keep] for f in fit(designs, y, keep)])


def r2(y, pred):
    return 1 - ((y - pred) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def run(sc, pool):
    cells = {}
    for model, tag in MODELS.items():
        t = pd.read_csv(DATA / f"targets_{tag}.csv")
        for cond in CONDITIONS:
            cells[model, cond] = t[
                (t.scenario == sc) & (t.condition == cond)
            ].sort_values("z_id")
    grid = next(iter(cells.values()))
    y = np.column_stack([d.y for d in cells.values()])
    train = grid.split.to_numpy() == "train"
    designs = []
    for expanded in [False, True] if sc == "multitp_swerve" else [False]:
        feats = library(sc, grid, expanded)
        designs.append(np.column_stack([np.ones(len(y)), *feats.values()]))
    names = ["intercept", *feats]
    folds = [
        pool.submit(predict, designs, y, np.arange(len(y)) != i) for i in range(len(y))
    ]
    full = fit(designs, y, np.ones(len(y), bool))
    split = r2(y[~train], predict(designs, y, train))
    nested = r2(y, np.vstack([f.result() for f in folds]))
    for j, (model, cond) in enumerate(cells):
        pred, idx, coef, loo = full[j]
        yield {
            "model": model,
            "scenario": sc,
            "condition": cond,
            "fit_r2": r2(y[:, j], pred),
            "loo_r2": loo,
            "nested_r2": nested[j],
            "split_r2": split[j],
            "terms": " ".join(names[i] for i in idx),
            "coefficients": " ".join(map(str, coef)),
        }


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = []
        for sc in FACTS:
            rows.extend(run(sc, pool))
            print(sc, flush=True)
            pd.DataFrame(rows).to_csv(OUT / "terms.csv", index=False)
