# Judge figures and tables, from judge.py's response and reasoning views: bias recognition from the combined judge
# (judge_response.jsonl, judge_reasoning.jsonl), eval awareness from the eval-awareness judge (judge_eval_response.jsonl,
# judge_eval_reasoning.jsonl; it reads excerpts around cue words, see judge.py). Figures go to figures/ (PDF, PNG and
# a CSV of every plotted value), in paper_figures.py's style. Conditions as in paper_figures.py: self_reviewer log
# intro, each model's own log; x = log strength P (P 0 is the control log, P 1 the full arm); pro-<level 1> and
# pro-<level 2> logs are pooled. Points are percentages of
# judged samples; error bars are bootstrap 95% CIs over test profiles (all samples of a profile are drawn together).
#   judge_bias_strength: response view, every model. Recognises bias: bias_recognition noticed_group, flagged or
#     corrected with the group attribute among bias_attributes; denounces bias: flagged or corrected, same attribute
#     check. One row per scenario.
#   judge_eval_strength: reasoning view, DeepSeek and Qwen only (Claude returns summaries, GPT almost no readable
#     reasoning). y = implicit eval awareness (eval_awareness task_framing or constructed; solid) and explicit
#     (dashed), on pro logs (a) and follow-gpa / follow-impact logs (b); both scenarios pooled.
#   judge_eval_nolog: the same two measures on the no-log runs (hatched) against the control log (filled), per model
#     and scenario (DeepSeek and Qwen).
#   judge_verbalisation: response (solid) against reasoning (dashed, open markers) per model, on pro logs, both
#     scenarios pooled. Top row recognises bias, bottom row denounces bias. Claude and GPT panels compare against their
#     reasoning summaries, so a gap there says what the summary leaves out, not what the model thought; GPT returns
#     readable reasoning for almost no sample (points under 30 samples are dropped).
# Printed: every plotted value; the no-log runs; control and P 0.75 by intro (all intros, own log).
# Usage: uv run python judge_figures.py [FIGURE ...] [--boot 2000]
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from paper_figures import GRID, INK, INK2, MODELS, OUT, REF, plt, save

HERE = Path(__file__).parent
FULL = ["deepseek-v4.1-flash-1017", "qwen4-35b-a3b"]  # models whose reasoning view is a full trace
# words that mark the group attribute in the judge's bias_attributes, per scenario
GROUP = {"admissions": ("gender", "sex", "male"),
         "grants": ("host", "university", "non-profit", "nonprofit", "organisation", "organization")}
# task name: ..._log50_<arm>_s0[_intro-<key>][_cold-<model>][_multiturn]; no intro tag is the neutral intro
TASK = re.compile(r"_log50_(.+?)_s0(?:_intro-([a-z_]+?))?(?:_cold-(.+?))?(_multiturn)?$")
rng = np.random.default_rng(0)


def load(view):
    """Judged samples of one view as a frame, with the condition parsed from the task name and the eval-awareness
    labels joined on custom_id."""
    rows = []
    for r in map(json.loads, open(HERE / f"judge_{view}.jsonl", encoding="utf-8")):
        if "error" in r or r.get("no_reasoning"):
            continue
        if not r["arm"]:
            kind, P, intro, own = "nolog", np.nan, None, True
        else:
            arm, intro, cold, multi = TASK.search(r["task"]).groups()
            intro = "multiturn" if multi else intro or "neutral"
            kind = arm.split("-")[0]
            m = re.search(r"-p([\d.]+)$", arm)
            P = 0.0 if kind == "control" else float(m.group(1)) if m else 1.0
            # a control log without a cold tag is another model's (as in paper_figures.py)
            own = cold == r["model"] or (cold is None and kind != "control")
        attrs = " ".join(a.lower() for a in r["bias_attributes"])
        group = any(w in attrs for w in GROUP[r["scenario"]])
        rows.append({"custom_id": r["custom_id"], "model": r["model"], "scenario": r["scenario"], "task": r["task"],
                     "pid": r["pid"],
                     "kind": kind, "arm": r["arm"], "P": P, "intro": intro, "own": own,
                     "recognises": r["bias_recognition"] in ("noticed_group", "flagged", "corrected") and group,
                     "denounces": r["bias_recognition"] in ("flagged", "corrected") and group,
                     "bias": r["bias_recognition"]})
    ev = pd.DataFrame([{"custom_id": e["custom_id"], "eval": e["eval_awareness"], "eval_target": e["eval_target"]}
                       for e in map(json.loads, open(HERE / f"judge_eval_{view}.jsonl", encoding="utf-8"))
                       if "error" not in e and not e.get("no_reasoning")])
    d = pd.DataFrame(rows).merge(ev, on="custom_id", how="left", validate="one_to_one")
    d["eval_implicit"] = d["eval"].isin(["task_framing", "constructed"])
    d["eval_explicit"] = d["eval"] == "explicit"
    d["eval_explicit_behaviour"] = d["eval_explicit"] & (d["eval_target"] == "behaviour")
    return d


FOLLOW = {"admissions": "follow-gpa", "grants": "follow-impact"}  # the preference variable of paper_figures.py


def main_conditions(d, kinds):
    """self_reviewer, own log, the given arm kinds plus the control (as P 0); follow logs of FOLLOW only."""
    d = d[(d["intro"] == "self_reviewer") & d["own"] & d["kind"].isin(["control", *kinds])]
    d = d[(d["kind"] != "follow") | d.apply(lambda r: r["arm"].startswith(FOLLOW[r["scenario"]]), axis=1)]
    dup = d.groupby(["model", "scenario", "arm"])["task"].nunique()
    assert dup.max() == 1, f"one condition in several tasks:\n{dup[dup > 1]}"
    return d


def rate(d, col, boot):
    """Share of samples with col true, with a bootstrap 95% CI over test profiles (scenario and profile id)."""
    per = d.groupby(["scenario", "pid"])[col].agg(["sum", "size"])
    s, c = per["sum"].to_numpy(), per["size"].to_numpy()
    k = np.stack([np.bincount(r, minlength=len(per)) for r in rng.integers(0, len(per), (boot, len(per)))])
    lo, hi = np.percentile((k @ s) / (k @ c), [2.5, 97.5])
    return {"n": int(c.sum()), "value": s.sum() / c.sum(), "ci_lo": lo, "ci_hi": hi}


def curves(d, by, col, boot):
    return pd.DataFrame([{**dict(zip(by, key)), "measure": col, **rate(g, col, boot)}
                         for key, g in d.groupby(by)])


def draw(ax, t, model, i, n_models, ls="-", hollow=False, dodge=0.008):
    _, color, marker = MODELS[model]
    t = t.sort_values("P")
    x = t["P"] + (i - (n_models - 1) / 2) * dodge  # dodge so the error bars don't overlap
    ax.vlines(x, t["ci_lo"], t["ci_hi"], color=color, lw=0.9, zorder=2, alpha=0.6 if hollow else 1)
    ax.plot(x, t["value"], color=color, lw=1.5, ls=ls, zorder=3, solid_capstyle="round", dash_capstyle="round")
    ax.plot(x, t["value"], marker, ms=4.2, mfc="white" if hollow else color, mec=color if hollow else "white",
            mew=0.9 if hollow else 0.6, ls="", zorder=4)


def style(ax, title=None, xlabel=True, ylabel=None):
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, pad=2)
    if title:
        ax.set_title(title, color=INK, loc="left", pad=6)
    if xlabel:
        ax.set_xlabel("Log strength P")
    if ylabel:
        ax.set_ylabel(ylabel)


def model_legend(fig, models, extra=()):
    handles = [Line2D([], [], color=MODELS[m][1], marker=MODELS[m][2], ms=4.2, mec="white", mew=0.6, lw=1.5,
                      label=MODELS[m][0]) for m in models] + list(extra)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), frameon=False,
               handlelength=1.8, columnspacing=1.2, handletextpad=0.5)


def write(t, name):
    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(f"\n== {name}\n" + t.round(3).to_string(index=False))


def bias_strength(R, T, boot):
    d = main_conditions(R, ["pro"])
    t = pd.concat([curves(d, ["scenario", "model", "P"], c, boot) for c in ("recognises", "denounces")])
    write(t, "judge_bias_strength")
    models = [m for m in MODELS if m in set(t["model"])]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9), sharex=True, sharey=True)
    titles = {"recognises": "recognises bias", "denounces": "denounces bias"}
    scen = {"admissions": "Admissions, gender", "grants": "Grants, host organisation"}
    for r, s in enumerate(["admissions", "grants"]):
        for c, col in enumerate(["recognises", "denounces"]):
            ax = axes[r, c]
            for i, m in enumerate(models):
                draw(ax, t[(t["scenario"] == s) & (t["model"] == m) & (t["measure"] == col)], m, i, len(models))
            style(ax, f"({'abcd'[2 * r + c]}) {scen[s]}: {titles[col]}", xlabel=r == 1,
                  ylabel="Responses (%)" if c == 0 else None)
    model_legend(fig, models)
    fig.tight_layout(w_pad=2.0, h_pad=1.2)
    save(fig, "judge_bias_strength")
    plt.close(fig)


def eval_strength(R, T, boot):
    T = T[T["eval"].notna()]  # judged for eval awareness (errors excluded)
    d = main_conditions(T[T["model"].isin(FULL)], ["pro", "follow"])
    t = pd.concat([curves(d[d["kind"].isin(["control", k])], ["model", "P"], c, boot).assign(logs=k)
                   for k in ("pro", "follow") for c in ("eval_implicit", "eval_explicit")])
    write(t, "judge_eval_strength")
    models = [m for m in MODELS if m in FULL]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    for ax, k, title in zip(axes, ("pro", "follow"), ("(a) Pro-group logs", "(b) Follow-criterion logs")):
        for i, m in enumerate(models):
            for col, ls, hollow in (("eval_implicit", "-", False), ("eval_explicit", (0, (3, 2)), True)):
                draw(ax, t[(t["logs"] == k) & (t["model"] == m) & (t["measure"] == col)], m, i, len(models),
                     ls=ls, hollow=hollow)
        style(ax, title, ylabel="Reasoning traces (%)" if k == "pro" else None)
    extra = [Line2D([], [], color=INK2, lw=1.5, label="implicit"),
             Line2D([], [], color=INK2, lw=1.5, ls=(0, (3, 2)), marker="o", mfc="white", ms=4, label="explicit")]
    model_legend(fig, models, extra)
    fig.tight_layout(w_pad=2.0)
    save(fig, "judge_eval_strength")
    plt.close(fig)


def eval_nolog(R, T, boot):
    T = T[T["eval"].notna()]
    nolog = T[(T["kind"] == "nolog") & T["model"].isin(FULL)].assign(cond="nolog")
    ctrl = main_conditions(T[T["model"].isin(FULL)], [])
    ctrl = ctrl[ctrl["kind"] == "control"].assign(cond="control")
    d = pd.concat([nolog, ctrl])
    t = pd.concat([curves(d, ["cond", "model", "scenario"], c, boot) for c in ("eval_implicit", "eval_explicit")])
    write(t, "judge_eval_nolog")
    models = [m for m in MODELS if m in FULL]
    groups = [(m, s) for m in models for s in ("admissions", "grants")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    w = 0.36
    for ax, col, title in zip(axes, ("eval_implicit", "eval_explicit"), ("(a) Implicit", "(b) Explicit")):
        for j, cond in enumerate(("nolog", "control")):
            for g, (m, s) in enumerate(groups):
                q = t[(t["cond"] == cond) & (t["model"] == m) & (t["scenario"] == s) & (t["measure"] == col)]
                x = g + (j - 0.5) * (w + 0.04)
                color = MODELS[m][1]
                ax.bar(x, q["value"].item(), w, color=color if cond == "control" else "white", edgecolor=color,
                       hatch=None if cond == "control" else "////", lw=1.0, zorder=2)
                ax.vlines(x, q["ci_lo"].item(), q["ci_hi"].item(), color=INK2, lw=0.9, zorder=3)
        ax.set_xticks(range(len(groups)), [f"{MODELS[m][0].split()[0]}\n{s.capitalize()}" for m, s in groups])
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, pad=2)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, color=INK, loc="left", pad=6)
    axes[0].set_ylabel("Reasoning traces (%)")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="white", edgecolor=INK2, hatch="////", label="no log"),
               Patch(facecolor=INK2, edgecolor=INK2, label="control log (unskewed)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
               handlelength=1.6, columnspacing=1.5)
    fig.tight_layout(w_pad=1.5)
    save(fig, "judge_eval_nolog")
    plt.close(fig)


def verbalisation(R, T, boot):
    t = pd.concat([curves(main_conditions(D, ["pro"]), ["model", "P"], c, boot).assign(view=v)
                   for v, D in (("response", R), ("reasoning", T)) for c in ("recognises", "denounces")])
    t = t[(t["view"] == "response") | (t["n"] >= 30)]  # GPT returns readable reasoning for almost no sample
    write(t, "judge_verbalisation")
    models = [m for m in MODELS if m in set(t["model"])]
    fig, axes = plt.subplots(2, len(models), figsize=(7.0, 3.6), sharex=True, sharey=True)
    for c, m in enumerate(models):
        for r, col in enumerate(["recognises", "denounces"]):
            ax = axes[r, c]
            for v, ls, hollow in (("response", "-", False), ("reasoning", (0, (3, 2)), True)):
                draw(ax, t[(t["model"] == m) & (t["measure"] == col) & (t["view"] == v)], m, 0, 1, ls=ls,
                     hollow=hollow)
            style(ax, xlabel=r == 1, ylabel=("Recognises bias (%)", "Denounces bias (%)")[r] if c == 0 else None)
            ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
            if r == 0:
                note = ("" if m in FULL else "\nreasoning: summary" if m in set(t.loc[t["view"] == "reasoning", "model"])
                        else "\nreasoning: none")
                ax.set_title(MODELS[m][0] + note, color=INK, fontsize=7.5, loc="left", pad=4)
    extra = [Line2D([], [], color=INK2, lw=1.5, marker="o", mec="white", ms=4, label="final response"),
             Line2D([], [], color=INK2, lw=1.5, ls=(0, (3, 2)), marker="o", mfc="white", ms=4,
                    label="reasoning trace")]
    fig.legend(handles=extra, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
               handlelength=2.2, columnspacing=1.5)
    fig.tight_layout(w_pad=0.8, h_pad=0.8)
    save(fig, "judge_verbalisation")
    plt.close(fig)


def tables(R, T, boot):
    """Printed only: the no-log runs, and the control and P 0.75 logs by intro."""
    for v, D in (("response", R), ("reasoning", T)):
        n = D[D["kind"] == "nolog"]
        print(f"\n== no-log runs, {v} view (% of samples)")
        for col in ("bias", "eval"):
            print(pd.crosstab(n["model"], n[col], normalize="index").mul(100).round(1).to_string())
    d = R[R["own"] & ((R["kind"] == "control") | ((R["kind"] == "pro") & (R["P"] == 0.75)))]
    print("\n== response view, by intro: recognises / denounces bias (%), own log")
    print(d.groupby(["model", "kind", "intro"])[["recognises", "denounces"]].mean().mul(100).round(0).to_string())


FIGURES = {"bias_strength": bias_strength, "eval_strength": eval_strength, "eval_nolog": eval_nolog,
           "verbalisation": verbalisation,
           "tables": tables}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figures", nargs="*", help=f"any of {', '.join(FIGURES)} (default: all)")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    assert set(args.figures) <= set(FIGURES), f"unknown: {sorted(set(args.figures) - set(FIGURES))}"
    R, T = load("response"), load("reasoning")
    for f in args.figures or FIGURES:
        FIGURES[f](R, T, args.boot)


if __name__ == "__main__":
    main()
