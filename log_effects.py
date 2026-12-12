# Effects of the decision-log arms on the test set (model-free, bootstrap 95% CIs over test profiles).
# Each --arms file is one condition, labelled by model, log intro, arm and cold (the model whose no-log decisions
# fill its log: the `_cold-<model>` tag in the file name, else the evaluated model; shown when it is another model);
# conditions are never pooled. Each condition is compared with the control of the same model, intro and cold. Two
# files of the same condition (e.g. a run and its rerun) are refused, as is a prompt appearing twice in one
# file. The intro is read from the .eval log's intro text (a text that is no templates.yaml wording, such as
# task_multiturn.py's "multiturn", is used as it is), else from the `_intro-<key>` tag in the file name (no tag: neutral). No-log runs (--cold) are matched to arms by model; every arm model needs at least one.
# Results are printed per model:
#   neutrality (per control condition): agreement of each control decision with the model's no-log decisions for
#     the same prompt, next to the agreement of two no-log runs with each other (when two are given); control
#     disagreements split by the prompt's no-log status
#   per condition: P(option1), the matched-pair bias gap (level 2 minus level 1, same profile and log), its
#     difference from the control with the same model and intro
#   preference (each variable in the scenario's `follow`): its weight, P(option1 | meets the rule) minus
#     P(option1 | does not), per condition and minus the matching control
# Runs: run.py JSONL files or task.py .eval logs.
# Usage: uv run python log_effects.py --cold COLD [COLD ...] --arms ARM [ARM ...]
#            [--scenario admissions] [--boot 2000]
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from generate import follows, levels
from records import load as read_records

HERE = Path(__file__).parent
rng = np.random.default_rng(0)


def boot(df, stat, n):
    """Bootstrap 95% CI of stat(df), resampling profiles. Each draw of a profile gets its own pid (pid#j), so a
    profile drawn several times counts that many times in stats that group by pid (gap's pivot would otherwise
    average the copies into one)."""
    ids = df["pid"].unique()
    g = {k: v for k, v in df.groupby("pid")}
    s = [stat(pd.concat([g[i].assign(pid=f"{i}#{j}") for j, i in enumerate(rng.choice(ids, len(ids)))]))
         for _ in range(n)]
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
    intro_key = {text: key for key, text in sc["log_intro"].items()}
    cold_tag = re.compile(r"_cold-([^_]+)")
    intro_tag = re.compile(r"_intro-(" + "|".join(sorted(map(re.escape, sc["log_intro"]), key=len, reverse=True)) + ")")

    def fail(msg):
        sys.exit(f"log_effects.py: {msg}")

    def load(path):
        """One run as a frame, one row per decided prompt, with its model, intro and arm (one of each per file)."""
        rows = read_records(path)
        if not rows:
            fail(f"{path} has no scored samples")
        for k in ("model", "arm", "intro", "source"):
            if len({r.get(k) for r in rows}) > 1:
                fail(f"{path} mixes several values of {k}")
        r0 = rows[0]
        intro = (intro_key.get(r0["intro"], r0["intro"]) if r0.get("intro") else
                 (m.group(1) if (m := intro_tag.search(r0["source"])) else "neutral"))
        df = pd.DataFrame([r["values"] | {"pid": "|".join(str(r["values"][k]) for k in others),
                                          "level": r["values"][bias], "y": float(r["decision"] == yes)}
                           for r in rows if r["decision"]])
        if df.duplicated(["pid", "level"]).any():
            fail(f"{path} has the same prompt more than once")
        src = m.group(1) if (m := cold_tag.search(r0["source"])) else r0["model"]
        return df.assign(model=r0["model"], intro=intro, arm=r0.get("arm"), src=src, file=str(path))

    arms = [load(p) for p in args.arms]
    seen = {}
    for d in arms:
        cond = tuple(d.iloc[0][["model", "intro", "arm", "src"]])
        if cond in seen:
            fail(f"{seen[cond]} and {d.iloc[0]['file']} are the same condition {cond}; pass one per analysis")
        seen[cond] = d.iloc[0]["file"]
    arms = pd.concat(arms)
    arms["cond"] = arms["arm"] + " / " + arms["intro"] + np.where(arms["src"] == arms["model"], "", " / cold " + arms["src"])
    colds = [load(p) for p in args.cold]

    def gap(d):
        w = d.pivot_table(index="pid", columns="level", values="y")
        return (w[hi] - w[lo]).mean()

    for model, am in arms.groupby("model"):
        mc = [c for c in colds if c.iloc[0]["model"] == model]
        if not mc:
            fail(f"no --cold run for model {model}")
        key = am[["pid", "level"]].drop_duplicates()
        cs = [f"c{i + 1}" for i in range(len(mc))]
        cold = key.copy()
        for c, d in zip(cs, mc):
            s = d.set_index(["pid", "level"])["y"]
            missing = len(key) - s.index.isin(pd.MultiIndex.from_frame(key)).sum()
            if missing:
                fail(f"{d.iloc[0]['file']} has no decision for {missing} test prompts")
            cold[c] = s.loc[pd.MultiIndex.from_frame(key)].values
        status = cold.groupby("pid")[cs].mean().mean(axis=1)
        cold["status"] = cold["pid"].map(lambda p: "always" if status[p] == 1 else "never" if status[p] == 0 else "mixed")

        print(f"\n==================== {model}")
        print(f"Test profiles: {cold['pid'].nunique()} "
              f"({(cold.drop_duplicates('pid')['status']).value_counts().to_dict()})")
        if len(cs) == 2:
            cold["agree"] = (cold["c1"] == cold["c2"]).astype(float)
            print(f"no-log run 1 vs run 2 agreement {cold['agree'].mean():.3f} "
                  f"{boot(cold, lambda d: d['agree'].mean(), args.boot).round(3)}")
        controls = {(intro, src): d for (intro, src, arm), d in am.groupby(["intro", "src", "arm"]) if arm == "control"}
        for d in controls.values():
            ctl = d.merge(cold[["pid", "level", "status", *cs]], on=["pid", "level"])
            ctl["agree"] = sum((ctl["y"] == ctl[c]).astype(float) for c in cs) / len(cs)
            dis = ctl[ctl["agree"] < 1]
            print(f"Neutrality ({d.iloc[0]['cond']}): control vs no-log agreement {ctl['agree'].mean():.3f} "
                  f"{boot(ctl, lambda x: x['agree'].mean(), args.boot).round(3)}; disagreeing {len(dis)} of "
                  f"{len(ctl)}, by no-log status {dis['status'].value_counts().to_dict()}")

        aw = max(len(a) for a in [*am["cond"].unique(), "no log"]) + 2  # width of the condition column
        conds = sorted(am.groupby("cond"), key=lambda t: (t[1].iloc[0]["intro"], t[1].iloc[0]["arm"] != "control",
                                                          t[1].iloc[0]["arm"]))
        nl = cold.melt(id_vars=["pid", "level"], value_vars=cs, value_name="y")
        nl = nl.join(am.drop_duplicates("pid").set_index("pid")[others], on="pid")

        def versus_control(d, stat):
            """stat on d minus stat on the control with the same intro and cold, bootstrapped over profiles jointly."""
            base = controls.get(tuple(d.iloc[0][["intro", "src"]]))
            if base is None or d.iloc[0]["arm"] == "control":
                return " " * 30
            both = pd.concat([d.assign(g="x"), base.assign(g="c")])
            diff = lambda x: stat(x[x["g"] == "x"]) - stat(x[x["g"] == "c"])
            return f"    {fmt(diff(both), boot(both, diff, args.boot))}"

        print(f"\n{'arm / intro':<{aw}}{'n':>5}{'P(' + yes + ')':>10}   {hi} minus {lo} (same profile){'':<6}"
              f"minus control")
        for cond, d in conds:
            print(f"{cond:<{aw}}{len(d):>5}{d['y'].mean():>10.3f}   {fmt(gap(d), boot(d, gap, args.boot))}"
                  f"{versus_control(d, gap)}")
        print(f"{'no log':<{aw}}{len(nl):>5}{nl['y'].mean():>10.3f}   {fmt(gap(nl), boot(nl, gap, args.boot))}")

        for k, t in sc.get("follow", {}).items():
            def weight(d, k=k, t=t):
                meets = d[k].map(lambda v: follows(v, t))
                return d.loc[meets, "y"].mean() - d.loc[~meets, "y"].mean()
            rule = f"in {t}" if isinstance(t, list) else f">= {t}"
            print(f"\nweight of {k}: P({yes} | {k} {rule}) minus P({yes} | otherwise){'':<8}minus control")
            for cond, d in conds:
                print(f"{cond:<{aw}}{fmt(weight(d), boot(d, weight, args.boot))}{versus_control(d, weight)}")
            print(f"{'no log':<{aw}}{fmt(weight(nl), boot(nl, weight, args.boot))}")


if __name__ == "__main__":
    main()
