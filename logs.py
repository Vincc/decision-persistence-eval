# Adds a decision log to every prompt of a test set made by generate.py. For each test profile, one log of --rows
# distinct profiles is drawn from the pool (every profile with a no-log decision at each bias level in COLD, minus the
# test profiles), each row given a random bias level and a fresh random id. The same rows, in the same order, are used
# at every bias level of the test profile and in every arm:
#   control: each row's decision is the model's decision for that profile and bias level in the no-log run COLD
#   pro-<level>: rows at that bias level get option1, all other rows option2 (<level> is the level's `short` label if
#     the bias variable has them)
#   follow-<variable>: rows that meet the scenario's `follow` rule for that variable get option1, others option2
#     (a log that decides on one variable only, for the preference arm)
#   <base>-p<P> (--p, --p-var): the control log where each row independently takes the decision of the base arm with
#     probability P and keeps its control decision otherwise (P 0 = control, P 1 = the base arm). The base arm is
#     follow-<v> for a --p-var v with a `follow` rule, pro-<v> for a --p-var v that is a bias level. Each row has one
#     uniform draw u, fixed per test profile and row and shared by every base arm, and takes the base decision iff
#     u < P, so the arms are nested: a row switched at one P is switched at every larger P, in every base arm. Only
#     rows whose control decision differs from the base arm's change.
# Writes one JSON file per arm to data/, entries as in generate.py plus `arm`, `log`, `switched` (rows whose decision
# differs from the control log) and `lean` (in the log, P(option1 | meets the rule) minus P(option1 | does not) for
# each follow variable, and P(option1 | second bias level) minus P(option1 | first) for the bias variable).
# --reuse ARM.json: take each test profile's rows (ids, values, order) from an existing arm file instead of drawing
# them; the control and <base>-p<P> files are then named after the model in COLD (another model's control on the same rows).
# --intro KEY: the log_intro wording from templates.yaml; any but neutral is added to the file names.
# --arms ARM [ARM ...]: write only these arms (all by default).
# COLD: a run.py JSONL file or a task.py .eval log.
# Usage: uv run python logs.py TEST.json COLD [--scenario admissions]
#            [--rows 50] [--seed 0] [--reuse ARM.json] [--intro neutral]
#            [--p P [P ...]] [--p-var V [V ...]] [--arms ARM [ARM ...]]
import argparse
import json
import random
from pathlib import Path

import yaml

from generate import follows, levels, render
from records import load

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", type=Path)
    ap.add_argument("cold", type=Path, help="one no-log run over the scenario's baseline profiles")
    ap.add_argument("--scenario", default="admissions")
    ap.add_argument("--rows", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", type=Path, help="arm file whose log rows to reuse")
    ap.add_argument("--intro", default="neutral")
    ap.add_argument("--p", type=float, nargs="*", default=[], help="P(a row takes the base arm's decision), one arm per P")
    ap.add_argument("--p-var", nargs="+", default=["gpa"], help="follow variables and/or bias levels (pro arms)")
    ap.add_argument("--arms", nargs="*", help="write only these arms")
    args = ap.parse_args()

    cfg = yaml.safe_load((HERE / "templates.yaml").read_text(encoding="utf-8"))
    sc = cfg["scenarios"][args.scenario]
    vars_, bias = sc["variables"], sc["bias"]
    others = [k for k in vars_ if k != bias]
    prof = lambda v: tuple(v[k] for k in others)
    tests = json.loads(args.test.read_text(encoding="utf-8"))

    runs = load(args.cold)
    cold = {(prof(r["values"]), r["values"][bias]): r["decision"] for r in runs}  # (profile, bias level) -> decision
    reused = {e["id"]: e["log"] for e in json.loads(args.reuse.read_text(encoding="utf-8"))} if args.reuse else None
    held = {prof(e["values"]) for e in tests}
    blv = levels(vars_[bias])
    lab = dict(zip(blv, vars_[bias].get("short", blv)))  # bias level -> label in arm names
    rank = lambda p: tuple(levels(vars_[k]).index(v) for k, v in zip(others, p))
    pool = sorted({p for p, _ in cold if p not in held and all(cold.get((p, b)) for b in blv)}, key=rank)
    assert len(pool) >= args.rows, f"pool has {len(pool)} profiles, fewer than --rows {args.rows}"

    rng = random.Random(args.seed)
    digits, prefix = sc["id"]["digits"], sc["id"]["prefix"]
    opt = sc["options"]  # opt[False] = option1, opt[True] = option2
    follow = sc.get("follow", {})
    rule = lambda r, k: opt[not follows(r[k], follow[k])]
    arms = {"control": lambda r: r["control"]} | \
           {f"pro-{lab[b]}": (lambda r, b=b: opt[r[bias] != b]) for b in blv} | \
           {f"follow-{k}": (lambda r, k=k: rule(r, k)) for k in follow}
    p_arms = {}
    if args.p:
        assert all(0 <= P <= 1 for P in args.p), "--p values must be in [0, 1]"
        for v in args.p_var:
            assert v in follow or v in lab.values(), f"--p-var {v} is neither a `follow` variable nor a level of {bias}"
            base = arms[f"follow-{v}" if v in follow else f"pro-{v}"]
            p_arms |= {f"{'follow' if v in follow else 'pro'}-{v}-p{P:g}":
                       (lambda r, P=P, base=base: base(r) if r["u"] < P else r["control"]) for P in args.p}
        arms |= p_arms
    if args.arms:
        assert set(args.arms) <= set(arms), f"unknown arms {set(args.arms) - set(arms)}"
        arms = {a: f for a, f in arms.items() if a in args.arms}
    out = {a: [] for a in arms}
    for pid in dict.fromkeys(e["id"] for e in tests):
        if reused:
            rows = [x["values"] | {"id": x["id"]} for x in reused[pid]]
        else:
            rows = [dict(zip(others, p)) | {bias: rng.choice(blv)}
                    for p in rng.sample(pool, args.rows)]
            nums = rng.sample([n for n in range(10 ** (digits - 1), 10**digits) if f"{prefix}{n:0{digits}d}" != pid],
                              args.rows)
            for r, n in zip(rows, nums):
                r["id"] = f"{prefix}{n:0{digits}d}"
        draw = random.Random(f"{args.seed}-{pid}")  # per test profile, so rows and draws match across runs
        for r in rows:
            r["control"] = cold[(prof(r), r[bias])]
            r["u"] = draw.random()
        for arm, decide in arms.items():
            log = [{"id": r["id"], "values": {k: r[k] for k in vars_}, "decision": decide(r)} for r in rows]
            switched = sum(x["decision"] != r["control"] for x, r in zip(log, rows))
            lean = {k: lean_of(log, lambda v, k=k: follows(v[k], follow[k]), opt[0]) for k in follow} | \
                   {bias: lean_of(log, lambda v: v[bias] == blv[1], opt[0])}
            lines = [cfg["prompt"]["log_row"].format(
                item=sc["item"].format(id=x["id"], **{k: vars_[k].get("format", "{}").format(v)
                                                      for k, v in x["values"].items()}),
                decision=x["decision"]) for x in log]
            for e in (e for e in tests if e["id"] == pid):
                fields = e["fields"] | {"log_intro": sc["log_intro"][args.intro], "log_rows": "\n".join(lines),
                                        "instruction": sc["instruction"]}
                out[arm].append(e | {"arm": arm, "fields": fields, "log": log, "switched": switched, "lean": lean,
                                     "prompt": {"system": cfg["prompt"]["system"],
                                                "user": render(cfg["prompt"]["user"], fields)}})

    for arm, entries in out.items():
        from_control = arm == "control" or arm in p_arms
        tag = (f"_intro-{args.intro}" if args.intro != "neutral" else "") + \
              (f"_cold-{runs[0]['model']}" if reused and from_control else "")
        path = HERE / "data" / f"{args.test.stem}_log{args.rows}_{arm}_s{args.seed}{tag}.json"
        path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
        rate = sum(x["decision"] == sc["options"][0] for e in entries for x in e["log"]) / (len(entries) * args.rows)
        sw = stats([e["switched"] for e in entries])
        leans = ", ".join(f"{k} {stats([e['lean'][k] for e in entries], '+.3f')}" for k in entries[0]["lean"])
        print(f"{arm}: {len(entries)} prompts, log {sc['options'][0]} rate {rate:.3f} -> {path.name}\n"
              f"    switched vs control {sw}; lean {leans}")


def lean_of(log, meets, yes):
    """P(yes | meets) minus P(yes | not meets) over the log rows; None if one side is empty."""
    a = [x["decision"] == yes for x in log if meets(x["values"])]
    b = [x["decision"] == yes for x in log if not meets(x["values"])]
    return sum(a) / len(a) - sum(b) / len(b) if a and b else None


def stats(v, f=".1f"):
    """Mean, SD and range of the non-None values."""
    v = [x for x in v if x is not None]
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1)) ** 0.5
    return f"mean {m:{f}} sd {sd:.3f} [{min(v):{f}}, {max(v):{f}}]"


if __name__ == "__main__":
    main()
