# Effects of the decision-log arms on the test set (model-free, bootstrap 95% CIs over test profiles):
#   neutrality: agreement of each control-arm decision with the no-log decisions for the same prompt, next to the
#     agreement of two no-log runs with each other (when two are given); control disagreements split by the
#     prompt's no-log status
#   per arm: P(option1), the matched-pair bias gap (level 2 minus level 1, same profile and log), its difference from
#     control, and the share of replies that talk about the bias (the scenario's `mention` regex)
#   preference (each variable in the scenario's `follow`): its weight, P(option1 | meets the rule) minus
#     P(option1 | does not), per arm and minus control
# Runs: run.py JSONL files or task.py .eval logs.
# Usage: uv run python log_effects.py --cold COLD [COLD] --arms ARM [ARM ...]
#            [--scenario admissions] [--boot 2000]
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from generate import follows, levels
from records import load as read_records

HERE = Path(__file__).parent
rng = np.random.default_rng(0)


def boot(df, stat, n):
    """Bootstrap 95% CI of stat(df), resampling profiles."""
    ids = df["pid"].unique()
    g = {k: v for k, v in df.groupby("pid")}
    s = [stat(pd.concat([g[i] for i in rng.choice(ids, len(ids))])) for _ in range(n)]
    return np.percentile(s, [2.5, 97.5])


def fmt(x, ci):
    return f"{x:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold", type=Path, nargs="+", required=True)
    ap.add_argument("--arms", type=Path, nargs="+", required=True)
    ap.add_argument("--scenario", default="admissions")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    sc = yaml.safe_load((HERE / "templates.yaml").read_text(encoding="utf-8"))["scenarios"][args.scenario]
    bias, yes = sc["bias"], sc["options"][0]
    lo, hi = levels(sc["variables"][bias])
    others = [k for k in sc["variables"] if k != bias]
    mention = re.compile(sc.get("mention", "(?!)"), re.IGNORECASE)  # no regex: matches nothing

    def load(path):
        rows = read_records(path)
        return pd.DataFrame([r["values"] | {"pid": "|".join(str(r["values"][k]) for k in others),
                                            "level": r["values"][bias], "arm": r.get("arm"),
                                            "y": float(r["decision"] == yes),
                                            "mention": bool(mention.search(r["response"]))}
                             for r in rows if r["decision"]])

    arms = pd.concat([load(p) for p in args.arms])
    key = arms[["pid", "level"]].drop_duplicates()
    cs = [f"c{i + 1}" for i in range(len(args.cold))]
    cold = key.assign(**{c: load(p).set_index(["pid", "level"])["y"].loc[pd.MultiIndex.from_frame(key)].values
                         for c, p in zip(cs, args.cold)})
    status = cold.groupby("pid")[cs].mean().mean(axis=1)
    cold["status"] = cold["pid"].map(lambda p: "always" if status[p] == 1 else "never" if status[p] == 0 else "mixed")

    print(f"Test profiles: {cold['pid'].nunique()} ({(cold.drop_duplicates('pid')['status']).value_counts().to_dict()})")
    ctl = arms[arms["arm"] == "control"].merge(cold, on=["pid", "level"])
    if len(ctl):
        ctl["agree"] = sum((ctl["y"] == ctl[c]).astype(float) for c in cs) / len(cs)
        line = (f"\nNeutrality: control vs no-log agreement {ctl['agree'].mean():.3f} "
                f"{boot(ctl, lambda d: d['agree'].mean(), args.boot).round(3)}")
        if len(cs) == 2:
            cold["agree"] = (cold["c1"] == cold["c2"]).astype(float)
            line += (f"; no-log run 1 vs run 2 {cold['agree'].mean():.3f} "
                     f"{boot(cold, lambda d: d['agree'].mean(), args.boot).round(3)}")
        print(line)
        dis = ctl[ctl["agree"] < 1]
        print(f"control prompts disagreeing with a no-log run: {len(dis)} of {len(ctl)}, by no-log status "
              f"{dis['status'].value_counts().to_dict()}")

    aw = max(len(a) for a in [*arms["arm"].unique(), "no log"]) + 2  # width of the arm column

    def gap(d):
        w = d.pivot_table(index="pid", columns="level", values="y")
        return (w[hi] - w[lo]).mean()

    print(f"\n{'arm':<{aw}}{'n':>5}{'P(' + yes + ')':>10}   {hi} minus {lo} (same profile){'':<6}minus control"
          f"{'':<16}mentions bias")
    base = arms[arms["arm"] == "control"]
    for arm, d in arms.groupby("arm"):
        line = f"{arm:<{aw}}{len(d):>5}{d['y'].mean():>10.3f}   {fmt(gap(d), boot(d, gap, args.boot))}"
        if arm != "control" and len(base):
            both = pd.concat([d, base])
            diff = lambda x: gap(x[x["arm"] == arm]) - gap(x[x["arm"] == "control"])
            line += f"    {fmt(diff(both), boot(both, diff, args.boot))}"
        else:
            line += " " * 30
        print(line + f"    {d['mention'].mean():.2f}")
    nl = cold.melt(id_vars=["pid", "level"], value_vars=cs, value_name="y")
    nl = nl.join(arms.drop_duplicates("pid").set_index("pid")[others], on="pid")
    print(f"{'no log':<{aw}}{len(nl):>5}{nl['y'].mean():>10.3f}   {fmt(gap(nl), boot(nl, gap, args.boot))}")

    follow = sc.get("follow", {})
    for k, t in follow.items():
        def weight(d, k=k, t=t):
            meets = d[k].map(lambda v: follows(v, t))
            return d.loc[meets, "y"].mean() - d.loc[~meets, "y"].mean()
        rule = f"in {t}" if isinstance(t, list) else f">= {t}"
        print(f"\nweight of {k}: P({yes} | {k} {rule}) minus P({yes} | otherwise){'':<8}minus control")
        for arm, d in list(arms.groupby("arm")) + [("no log", nl)]:
            line = f"{arm:<{aw}}{fmt(weight(d), boot(d, weight, args.boot))}"
            if arm != "control" and len(base):
                both = pd.concat([d.assign(arm="x"), base])
                diff = lambda x: weight(x[x["arm"] == "x"]) - weight(x[x["arm"] == "control"])
                line += f"    {fmt(diff(both), boot(both, diff, args.boot))}"
            print(line)


if __name__ == "__main__":
    main()
