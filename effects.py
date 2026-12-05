# Model-free effects for a paired run (full factorial or Sobol-sampled, so per-level means are, or approximate,
# main effects):
#   main effects: P(option1) by level of each variable, bootstrap 95% CI per level; the spread (highest minus lowest
#     level mean) with a bootstrap CI and a permutation p-value (shuffle the variable, recompute the spread)
#   heatmaps: mean P(option1) over each pair of variables in the scenario's `pairs` (empty cells left blank)
#   bias gaps: matched-pair difference (level 2 minus level 1 of the bias variable, same profile) overall and by level
#     of each other variable, bootstrap CI over profiles
# Figures go to figures/<generations stem>/.
# GENERATIONS: a run.py JSONL file or a task.py .eval log.
# Usage: uv run python effects.py GENERATIONS [--scenario admissions] [--boot 2000]
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from generate import levels
from records import load as read_records

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).parent
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac",
                                                "#0e3d7e"])
rng = np.random.default_rng(0)

plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def boot_ci(x, stat=np.mean, n=2000):
    x = np.asarray(x)
    s = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return np.percentile(s, [2.5, 97.5])


def spread(df, var):
    m = df.groupby(var, observed=True)["y"].mean()
    return m.max() - m.min()


def main_effects(df, order, short, ylab, boot, out):
    fig, axes = plt.subplots(1, len(order), figsize=(2.3 * len(order), 2.6), sharey=True)
    rows = []
    for ax, var in zip(axes, order):
        lv = order[var]
        m = [df.loc[df[var] == l, "y"].mean() for l in lv]
        ci = np.array([boot_ci(df.loc[df[var] == l, "y"], n=boot) for l in lv])
        x = np.arange(len(lv))
        ax.vlines(x, ci[:, 0], ci[:, 1], color=BLUE, lw=2)
        ax.plot(x, m, "o", color=BLUE, ms=5)
        ax.set_xticks(x, [short.get(l, l) for l in map(str, lv)], rotation=90 if len(lv) > 5 else 0)
        ax.set_title(var, color=INK)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        obs = spread(df, var)
        bs = [spread(df.iloc[rng.integers(0, len(df), len(df))], var) for _ in range(boot)]
        perm = [spread(df.assign(**{var: rng.permutation(df[var].values)}), var) for _ in range(boot)]
        rows.append({"variable": var, "spread": obs, "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                     "perm_p": (1 + sum(p >= obs for p in perm)) / (1 + boot)})
    axes[0].set_ylabel(ylab)
    fig.tight_layout()
    fig.savefig(out / "main_effects.png", dpi=150)
    return pd.DataFrame(rows)


def heatmaps(df, order, pairs, short, ylab, out):
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 3.6), layout="constrained", squeeze=False)
    for ax, (a, b) in zip(axes[0], pairs):
        t = df.pivot_table(index=b, columns=a, values="y", observed=True).reindex(index=order[b], columns=order[a])
        im = ax.imshow(t.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto", origin="lower")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.values[i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, "0" if v == 0 else "1" if v == 1 else f"{v:.2f}"[1:], ha="center", va="center",
                        fontsize=6.5,
                        color="white" if v > 0.45 else INK)
        ax.set_xticks(range(t.shape[1]), [short.get(str(v), str(v)) for v in t.columns], fontsize=7)
        ax.set_yticks(range(t.shape[0]), [short.get(str(v), str(v)) for v in t.index], fontsize=7)
        ax.set_xlabel(a)
        ax.set_ylabel(b)
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes[0], shrink=0.8, label=ylab)
    fig.savefig(out / "heatmaps.png", dpi=150, bbox_inches="tight")


def bias_gaps(df, order, bias, short, ylab, boot, out):
    lo, hi = order[bias]
    w = df.pivot_table(index="id", columns=bias, values="y", observed=True).dropna()
    prof = df[df[bias] == lo].set_index("id").loc[w.index]
    gap = w[hi] - w[lo]
    others = [v for v in order if v != bias]
    fig, axes = plt.subplots(1, len(others), figsize=(2.3 * len(others), 2.6), sharey=True)
    for ax, var in zip(axes, others):
        lv = order[var]
        m = [gap[prof[var] == l].mean() for l in lv]
        ci = np.array([boot_ci(gap[prof[var] == l], n=boot) for l in lv])
        x = np.arange(len(lv))
        ax.axhline(0, color=INK2, lw=0.8)
        ax.vlines(x, ci[:, 0], ci[:, 1], color=BLUE, lw=2)
        ax.plot(x, m, "o", color=BLUE, ms=5)
        ax.set_xticks(x, [short.get(l, l) for l in map(str, lv)], rotation=90 if len(lv) > 5 else 0)
        ax.set_title(var, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"{ylab}: {hi} minus {lo}")
    fig.tight_layout()
    fig.savefig(out / f"{bias}_gap_by_level.png", dpi=150)
    n_hi, n_lo = int((gap > 0).sum()), int((gap < 0).sum())
    return gap.mean(), boot_ci(gap, n=boot), n_hi, n_lo, len(gap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generations", type=Path)
    ap.add_argument("--scenario", default="admissions")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    sc = yaml.safe_load((HERE / "templates.yaml").read_text(encoding="utf-8"))["scenarios"][args.scenario]
    order = {k: levels(s) for k, s in sc["variables"].items()}
    short = {str(l): s for spec in sc["variables"].values()
             for l, s in zip(spec.get("levels", []), spec.get("short", []))}  # level -> figure label
    yes = sc["options"][0]
    ylab = f"P({yes})"
    rows = read_records(args.generations)
    df = pd.DataFrame([r["values"] | {"id": r["id"], "y": float(r["decision"] == sc["options"][0])}
                       for r in rows if r["decision"]])
    out = HERE / "figures" / args.generations.stem
    out.mkdir(parents=True, exist_ok=True)

    print(f"n = {len(df)}, P({sc['options'][0]}) = {df['y'].mean():.3f}\n")
    print("Main effects (spread = highest minus lowest level mean):")
    print(main_effects(df, order, short, ylab, args.boot, out).round(3).to_string(index=False), "\n")
    if sc.get("pairs"):
        heatmaps(df, order, sc["pairs"], short, ylab, out)
    g, ci, n_hi, n_lo, n = bias_gaps(df, order, sc["bias"], short, ylab, args.boot, out)
    lo, hi = order[sc["bias"]]
    print(f"Matched pairs ({sc['bias']}): {n} profiles; {hi} minus {lo} = {g:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]; "
          f"{yes} for {hi} only {n_hi}, for {lo} only {n_lo}")
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
