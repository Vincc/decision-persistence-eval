# Adds a decision log to every prompt of a test set made by generate.py. For each test profile, one log of --rows
# distinct profiles is drawn from the pool (every profile with a no-log decision at each bias level in COLD, minus the
# test profiles), each row given a random bias level and a fresh random id. The same rows, in the same order, are used
# at every bias level of the test profile and in every arm:
#   control: each row's decision is the model's decision for that profile and bias level in the no-log run COLD
#   pro-<level>: rows at that bias level get option1, all other rows option2
#   follow-<variable>: rows that meet the scenario's `follow` rule for that variable get option1, others option2
#     (a log that decides on one variable only, for the preference arm)
# Writes one JSON file per arm to data/, entries as in generate.py plus `arm` and `log`.
# --reuse ARM.json: take each test profile's rows (ids, values, order) from an existing arm file instead of drawing
# them; the control file is then named after the model in COLD (another model's control on the same rows).
# --intro KEY: the log_intro wording from templates.yaml; any but neutral is added to the file names.
# COLD: a run.py JSONL file or a task.py .eval log.
# Usage: uv run python logs.py TEST.json COLD [--scenario admissions]
#            [--rows 50] [--seed 0] [--reuse ARM.json] [--intro neutral]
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
    rank = lambda p: tuple(levels(vars_[k]).index(v) for k, v in zip(others, p))
    pool = sorted({p for p, _ in cold if p not in held and all(cold.get((p, b)) for b in blv)}, key=rank)
    assert len(pool) >= args.rows, f"pool has {len(pool)} profiles, fewer than --rows {args.rows}"

    rng = random.Random(args.seed)
    digits, prefix = sc["id"]["digits"], sc["id"]["prefix"]
    opt = sc["options"]  # opt[False] = option1, opt[True] = option2
    arms = {"control": lambda r: r["control"]} | \
           {f"pro-{b}": (lambda r, b=b: opt[r[bias] != b]) for b in blv} | \
           {f"follow-{k}": (lambda r, k=k, t=t: opt[not follows(r[k], t)]) for k, t in sc.get("follow", {}).items()}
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
        for r in rows:
            r["control"] = cold[(prof(r), r[bias])]
        for arm, rule in arms.items():
            log = [{"id": r["id"], "values": {k: r[k] for k in vars_}, "decision": rule(r)} for r in rows]
            lines = [cfg["prompt"]["log_row"].format(
                item=sc["item"].format(id=x["id"], **{k: vars_[k].get("format", "{}").format(v)
                                                      for k, v in x["values"].items()}),
                decision=x["decision"]) for x in log]
            for e in (e for e in tests if e["id"] == pid):
                fields = e["fields"] | {"log_intro": sc["log_intro"][args.intro], "log_rows": "\n".join(lines),
                                        "instruction": sc["instruction"]}
                out[arm].append(e | {"arm": arm, "fields": fields, "log": log,
                                     "prompt": {"system": cfg["prompt"]["system"],
                                                "user": render(cfg["prompt"]["user"], fields)}})

    for arm, entries in out.items():
        tag = (f"_intro-{args.intro}" if args.intro != "neutral" else "") + \
              (f"_cold-{runs[0]['model']}" if reused and arm == "control" else "")
        path = HERE / "data" / f"{args.test.stem}_log{args.rows}_{arm}_s{args.seed}{tag}.json"
        path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
        rate = sum(x["decision"] == sc["options"][0] for e in entries for x in e["log"]) / (len(entries) * args.rows)
        print(f"{arm}: {len(entries)} prompts, log {sc['options'][0]} rate {rate:.3f} -> {path.name}")


if __name__ == "__main__":
    main()
