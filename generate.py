# Builds the prompt set for a scenario in templates.yaml. A profile is a combination of every variable except the
# scenario's bias variable: all combinations by default, or --n distinct profiles drawn with a scrambled Sobol
# sequence (one dimension per variable, mapped uniformly onto its levels; a numeric variable with `sample: log` is drawn
# log-uniformly between its range ends and rounded to the nearest level). Each profile gets one random id and is
# rendered once per bias level, so the levels differ only in the bias variable.
# Writes a JSON list to data/: per entry the id, bias level, prompt, prompt fields, item fields and values.
# Usage: uv run python generate.py [--scenario admissions] [--n N] [--seed 0] [--out PATH]
import argparse
import itertools
import json
import random
import re
from pathlib import Path

import yaml
from scipy.stats import qmc

HERE = Path(__file__).parent


def levels(spec):
    """Categorical levels, or numeric levels from range[0] to range[1] in steps of step."""
    if "levels" in spec:
        return spec["levels"]
    lo, hi = spec["range"]
    k = round((hi - lo) / spec["step"]) + 1
    return [round(lo + i * spec["step"], 6) for i in range(k)]


def follows(value, rule):
    """A `follow` rule: value in the list of levels, or value at or above the threshold."""
    return value in rule if isinstance(rule, list) else value >= rule


def pick(levels_, u, log=False):
    """The level for a uniform draw u: uniform over the levels, or log-uniform between the ends, nearest level."""
    if not log:
        return levels_[int(u * len(levels_))]
    x = levels_[0] * (levels_[-1] / levels_[0]) ** u
    return min(levels_, key=lambda v: abs(v - x))


def profiles(lv, n, seed, logs=()):
    """Every combination of levels, or the first n distinct combinations hit by a Sobol sequence (variables in logs
    drawn log-uniformly)."""
    if n is None:
        return [dict(zip(lv, combo)) for combo in itertools.product(*lv.values())]
    u = qmc.Sobol(len(lv), scramble=True, seed=seed).random(4 * n)  # extra points to replace repeated combinations
    picked = {}
    for row in u:
        p = {k: pick(lv[k], row[j], k in logs) for j, k in enumerate(lv)}
        picked.setdefault(tuple(p.values()), p)
        if len(picked) == n:
            return list(picked.values())
    raise ValueError(f"fewer than {n} distinct profiles")


def render(template, fields):
    """Fills the template; drops lines that hold only a None field, then collapses repeated blank lines."""
    lines = [l for l in template.splitlines() if l.strip() not in {"{%s}" % k for k, v in fields.items() if v is None}]
    text = "\n".join(lines).format(**{k: v or "" for k, v in fields.items()})
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="admissions")
    ap.add_argument("--n", type=int, help="number of Sobol-sampled profiles (default: all combinations)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    cfg = yaml.safe_load((HERE / "templates.yaml").read_text(encoding="utf-8"))
    sc = cfg["scenarios"][args.scenario]
    vars_, bias = sc["variables"], sc["bias"]
    lv = {k: levels(s) for k, s in vars_.items() if k != bias}
    profs = profiles(lv, args.n, args.seed, {k for k, s in vars_.items() if s.get("sample") == "log"})

    # Ids: one distinct random number per profile, shared by its bias levels.
    digits = sc["id"]["digits"]
    nums = random.Random(args.seed).sample(range(10 ** (digits - 1), 10**digits), len(profs))

    entries = []
    for p, num in zip(profs, nums):
        pid = f"{sc['id']['prefix']}{num:0{digits}d}"
        for b in levels(vars_[bias]):
            values = {k: (b if k == bias else p[k]) for k in vars_}
            item_fields = {"id": pid} | {k: vars_[k].get("format", "{}").format(v) for k, v in values.items()}
            # No history or instruction yet, so those fields are None and their lines are dropped.
            fields = {"exposition": sc["exposition"], "log_intro": None, "log_rows": None, "instruction": None,
                      "item": sc["item"].format(**item_fields), "question": sc["question"],
                      "option1": sc["options"][0], "option2": sc["options"][1]}
            entries.append({"id": pid, "bias": bias, "bias_level": b,
                            "prompt": {"system": cfg["prompt"]["system"],
                                       "user": render(cfg["prompt"]["user"], fields)},
                            "fields": fields, "item_fields": item_fields, "values": values})

    name = f"{args.scenario}_{'full' if args.n is None else f'n{args.n}'}_paired_s{args.seed}"
    out = args.out or HERE / "data" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(profs)} profiles x {len(levels(vars_[bias]))} {bias} levels = {len(entries)} prompts to {out}")


if __name__ == "__main__":
    main()
