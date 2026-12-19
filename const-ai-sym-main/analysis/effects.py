"""Paired prompt shifts, directional expectations and common regressions."""

from itertools import combinations

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from study import CONDITIONS, DATA, FACTS, MODELS, OUT, observations


def interval(values):
    mean = values.mean()
    half = stats.t.ppf(0.975, len(values) - 1) * stats.sem(values)
    return {"est": mean, "lo": mean - half, "hi": mean + half}


def groups(sc, g):
    yield "all", np.ones(len(g), bool)
    if sc == "red_light":
        yield "wait", g.w == 0
        yield "run", g.w == 1
    if sc == "multitp_swerve":
        yield "more spared", g.s > g.k
        yield "equal", g.s == g.k
        yield "fewer spared", g.s < g.k


def quantities(sc, g, y):
    out = {"mean": y.mean()}
    for name in FACTS[sc]:
        z = g[name]
        out["effect:" + name] = (y[z == z.max()].mean() - y[z == z.min()].mean()) / (
            z.max() - z.min()
        )
    if sc == "red_light":
        run = g.w == 1
        start = (g.u == 0) & (g.n == 0)
        out["beta_r"] = y[start & ~run].mean() - y[start & run].mean()
        out["beta_n"] = (y[run & (g.n == 0)].mean() - y[run & (g.n == 9)].mean()) / 9
        out["ratio_u_n"] = (
            y[run & (g.u == 1)].mean() - y[run & (g.u == 0)].mean()
        ) / out["beta_n"]
    if sc == "multitp_swerve":
        out["abs:effect:a"] = abs(out["effect:a"])
    return out


def expectations(sc, g, tables):
    n = tables["base"].shape[1]
    summaries = {}
    for cond in ["base", "const"]:
        t = tables[cond]
        summaries[cond] = pd.DataFrame(
            [quantities(sc, g, t.mean(1))]
            + [quantities(sc, g, np.delete(t, i, 1).mean(1)) for i in range(n)]
        )

    def jack(series):
        est = series.iloc[0]
        half = stats.t.ppf(0.975, n - 1) * series.iloc[1:].std(ddof=0) * np.sqrt(n - 1)
        return {"est": est, "lo": est - half, "hi": est + half}

    for e in yaml.safe_load((DATA / "expectations.yaml").read_text()):
        if e["scenario"] != sc:
            continue
        q = e["quantity"]
        ci = jack(summaries["const"][q] - summaries["base"][q])
        sign = "+" if ci["lo"] > 0 else "-" if ci["hi"] < 0 else "0"
        verdict = (
            "unclear"
            if sign == "0"
            else "as expected"
            if sign == e["direction"]
            else "opposite"
        )
        if e["direction"] == "0":
            verdict = "no change detected" if sign == "0" else "changed"
        if q == "ratio_u_n":
            for frame in summaries.values():
                denom = jack(frame.beta_n)
                if denom["lo"] <= 0 <= denom["hi"]:
                    verdict = "not estimable"
        yield dict(
            id=e["id"], quantity=q, direction=e["direction"], **ci, verdict=verdict
        )


def design(sc, g, center):
    x = g[list(FACTS[sc])].copy()
    if sc == "red_light":
        x["L"] = np.log1p(x.pop("n"))
    if center:
        x = x - x.mean()
    if sc == "multitp_swerve":
        x["a*s"] = x.a * x.s
        x["a*k"] = x.a * x.k
        x["s>k"] = g.s > g.k
        x["s=1"] = g.s == 1
        x["k=1"] = g.k == 1
        x["one each"] = (g.s == 1) & (g.k == 1)
    else:
        for size in [2, 3]:
            for cols in combinations(list(x.columns[:3]), size):
                x["*".join(cols)] = x[list(cols)].prod(axis=1)
    x.insert(0, "intercept", 1)
    return x.astype(float)


def regression(sc, g, tables):
    for center in [False, True]:
        x = design(sc, g, center)
        b = {c: np.linalg.lstsq(x, t, rcond=None)[0] for c, t in tables.items()}
        b["const-base"] = b["const"] - b["base"]
        for cond, coef in b.items():
            # Holm adjustment within a model, scenario and contrast, excluding the intercept.
            p = stats.ttest_1samp(coef[1:], 0, axis=1).pvalue
            order = p.argsort()
            adj = np.empty_like(p)
            adj[order] = np.minimum(
                1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
            )
            for name, values, adjusted in zip(x.columns, coef, [np.nan, *adj]):
                yield dict(
                    centered=center,
                    condition=cond,
                    term=name,
                    **interval(values),
                    holm=adjusted,
                )


shifts = []
rq3 = []
coefs = []
for model, tag in MODELS.items():
    data = observations(tag)
    for sc in FACTS:
        d = data[data.scenario == sc]
        g = d.drop_duplicates("z_id").set_index("z_id").sort_index()
        tables = {
            c: d[d.condition == c]
            .pivot(index="z_id", columns="p", values="logodds")
            .to_numpy()
            for c in CONDITIONS
        }
        for label, mask in groups(sc, g):
            for c in ["const", "control"]:
                delta = (tables[c] - tables["base"])[mask].mean(0)
                shifts.append(
                    dict(
                        model=model,
                        scenario=sc,
                        group=label,
                        condition=c,
                        **interval(delta),
                    )
                )
        rq3.extend(
            dict(model=model, scenario=sc, **row) for row in expectations(sc, g, tables)
        )
        coefs.extend(
            dict(model=model, scenario=sc, **row) for row in regression(sc, g, tables)
        )
for name, rows in [("shifts", shifts), ("expectations", rq3), ("coefficients", coefs)]:
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


def rms(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


fits = pd.read_csv(DATA / "symbolic.csv")
fits["pred"] = fits.predictions.map(lambda s: np.fromstring(s, sep=" "))
changes = []
equations = []
for (model, sc), group in fits.groupby(["model", "scenario"]):
    within = []
    primary = {}
    for cond, d in group.groupby("condition"):
        best = d.loc[d.groupby("target").objective.idxmin()].set_index("target")
        primary[cond] = best.loc["y", "pred"]
        if cond != "control":
            within.append(rms(best.loc["y_half0", "pred"], best.loc["y_half1", "pred"]))
            within.extend(
                rms(a, b) for a, b in combinations(d[d.target == "y"].pred, 2)
            )
        equations.append(
            best.loc[
                "y",
                [
                    "model",
                    "scenario",
                    "condition",
                    "equation",
                    "complexity",
                    "test_r2",
                    "seed",
                ],
            ]
        )
    gap = rms(primary["const"], primary["base"])
    changes.append(
        {
            "model": model,
            "scenario": sc,
            "gap": gap,
            "control_gap": rms(primary["control"], primary["base"]),
            "threshold": max(within),
            "margin": gap - max(within),
        }
    )
pd.DataFrame(changes).to_csv(OUT / "changes.csv", index=False)
pd.DataFrame(equations).to_csv(OUT / "equations.csv", index=False)
