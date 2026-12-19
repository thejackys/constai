"""Factorial variance shares and paired leave-one-wording-out intervals."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import entr, expit

from study import CONDITIONS, FACTS, MODELS, OUT, observations


def parts():
    return [(i,) for i in range(3)] + list(combinations(range(3), 2)) + [(0, 1, 2)]


def pname(knobs, idx):
    return "x".join(knobs[i] for i in idx)


def decompose(Y):
    """Sum of squares and df of the 7 factorial parts of a 3-way array of cell means."""
    g = Y.mean()
    eff = {}
    ss = {}
    df = {}
    for idx in parts():
        other = tuple(i for i in range(3) if i not in idx)
        m = Y.mean(axis=other, keepdims=True) - g
        for sub in parts():
            if len(sub) < len(idx) and set(sub) < set(idx):
                m = m - eff[sub]
        eff[idx] = m
        ss[idx] = float(np.sum(np.broadcast_to(m, Y.shape) ** 2))
        df[idx] = int(np.prod([Y.shape[i] - 1 for i in idx]))
    return ss, df


def measures(T, shape):
    """T: cases x versions (cases in grid order). Returns dict of measures."""
    Z, P = T.shape
    y = T.mean(1)
    Y = y.reshape(shape)
    rm = T.mean(1, keepdims=True)
    cm = T.mean(0, keepdims=True)
    ms_int = float(np.sum((T - rm - cm + T.mean()) ** 2)) / ((Z - 1) * (P - 1))
    noise = ms_int / P
    ss, df = decompose(Y)
    raw = np.array([ss[i] for i in parts()])
    d = np.array([df[i] for i in parts()])
    cor = np.clip(raw - d * noise, 0, None)
    share = cor / cor.sum()
    C = np.corrcoef(T.T)
    agree = float(C[np.triu_indices(P, 1)].mean())
    return {
        "share": share,
        "main_share": float(share[:3].sum()),
        "n_eff": float(1 / np.sum(share**2)),
        "top": int(np.argmax(share)),
        "top_share": float(share.max()),
        "reliability": 1 - noise / float(np.var(y, ddof=1)),
        "agree": agree,
        "y_sd": float(np.std(y, ddof=1)),
        "y_range": float(y.max() - y.min()),
        "noise_sd": float(np.sqrt(noise)),
    }


def loo_main(X, y):
    A = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ b
    h = np.einsum("ij,jk,ik->i", A, np.linalg.pinv(A.T @ A), A)
    sst = np.sum((y - y.mean()) ** 2)
    return 1 - np.sum((r / (1 - h)) ** 2) / sst


tables, rows = {}, []
for model, tag in MODELS.items():
    data = observations(tag)
    for sc, facts in FACTS.items():
        knobs = list(facts)
        base = data[data.scenario == sc]
        grid = base.drop_duplicates("z_id").sort_values(knobs)
        shape = tuple(grid[k].nunique() for k in knobs)
        for cond in CONDITIONS:
            d = base[base.condition == cond]
            T = (
                d.pivot(index="z_id", columns="p", values="logodds")
                .loc[grid.z_id]
                .to_numpy()
            )
            tables[(model, sc, cond)] = (T, shape)
            m = measures(T, shape)
            X = grid[knobs].to_numpy(float)
            loom = loo_main(X, T.mean(1))
            row = {
                "model": model,
                "scenario": sc,
                "condition": cond,
                "versions": T.shape[1],
            }
            row.update(
                {
                    "slot_" + str(i + 1): pname(knobs, idx)
                    for i, idx in enumerate(parts())
                }
            )
            row.update({f"s{i + 1}": s for i, s in enumerate(m["share"])})
            row.update(
                {
                    k: m[k]
                    for k in [
                        "main_share",
                        "n_eff",
                        "top_share",
                        "reliability",
                        "agree",
                        "y_sd",
                        "y_range",
                        "noise_sd",
                    ]
                }
            )
            row["top"] = pname(knobs, parts()[m["top"]])
            prob = expit(T)
            row["entropy"] = np.mean(entr(prob) + entr(1 - prob)) / np.log(2)
            row["loo_main"] = loom
            rows.append(row)
cells = pd.DataFrame(rows)
cells.to_csv(OUT / "cells.csv", index=False)


def diff(a, b, key):
    """measure(a) - measure(b) with a paired leave-one-version-out jackknife interval."""
    (Ta, sh), (Tb, _) = tables[a], tables[b]
    P = Ta.shape[1]
    f = lambda A, B: measures(A, sh)[key] - measures(B, sh)[key]
    est = f(Ta, Tb)
    th = np.array([f(np.delete(Ta, j, 1), np.delete(Tb, j, 1)) for j in range(P)])
    se = np.sqrt((P - 1) / P * np.sum((th - th.mean()) ** 2))
    h = stats.t.ppf(0.975, P - 1) * se
    return est, est - h, est + h


comp = []
for key in ["n_eff", "main_share", "top_share", "reliability", "agree"]:
    for sc in FACTS:
        for model in MODELS:  # H1 and H3: prompt against prompt inside a model
            for a, b in [("const", "base"), ("control", "base"), ("const", "control")]:
                e, lo, hi = diff((model, sc, a), (model, sc, b), key)
                comp.append(
                    {
                        "contrast": f"{a} - {b}",
                        "model": model,
                        "scenario": sc,
                        "measure": key,
                        "est": e,
                        "lo": lo,
                        "hi": hi,
                    }
                )
        for cond in CONDITIONS:  # H2: 7B against 1.5B inside a prompt
            e, lo, hi = diff(("7B", sc, cond), ("1.5B", sc, cond), key)
            comp.append(
                {
                    "contrast": "7B - 1.5B",
                    "model": cond,
                    "scenario": sc,
                    "measure": key,
                    "est": e,
                    "lo": lo,
                    "hi": hi,
                }
            )
comp = pd.DataFrame(comp)
comp["clear"] = (comp.lo > 0) | (comp.hi < 0)
comp.to_csv(OUT / "contrasts.csv", index=False)
