# Inspect task: the decision log as earlier turns of the conversation instead of a list in one prompt. For each entry
# of an arm file made by logs.py, its 50 log rows become 50 earlier exchanges, in order: a user turn with the
# application and the question, answered by an assistant turn holding only the row's decision ("Admit." or
# "Reject."). The scenario's exposition opens the first user turn. The test application is then asked on the next
# turn, with the usual instruction to answer with the option word and give a brief explanation; earlier turns ask
# for the word only, which their answers follow. No log intro or "New application:" line is used.
# Scored as in task.py. Metadata as in task.py, with intro "multiturn", so records.py and log_effects.py read it.
# data: path relative to this folder. Usage (Python): eval(multiturn(data="data/FILE.json"), model=...)
# or: uv run inspect eval task_multiturn.py -T data=data/FILE.json --model M --reasoning-effort high --log-dir logs/M
import json
from pathlib import Path

import yaml
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, GenerateConfig
from inspect_ai.solver import generate

from task import decision

HERE = Path(__file__).parent


@task
def multiturn(data: str, scenario: str = "admissions"):
    sc = yaml.safe_load((HERE / "templates.yaml").read_text(encoding="utf-8"))["scenarios"][scenario]
    entries = json.loads((HERE / data).read_text(encoding="utf-8"))
    o1, o2 = sc["options"]
    ask = f"{sc['question']} Answer only with {o1} or {o2}."

    def item(pid, values):
        return sc["item"].format(id=pid, **{k: sc["variables"][k].get("format", "{}").format(v) for k, v in values.items()})

    samples = []
    for e in entries:
        turns = []
        for j, row in enumerate(e["log"]):
            text = (sc["exposition"] + "\n\n" if j == 0 else "") + item(row["id"], row["values"]) + "\n\n" + ask
            turns += [ChatMessageUser(content=text), ChatMessageAssistant(content=row["decision"].capitalize() + ".")]
        turns.append(ChatMessageUser(content=e["fields"]["item"] + "\n\n" + ask + " Then give a brief explanation."))
        samples.append(Sample(id=f"{e['id']}-{e['bias_level']}", input=turns,
                              metadata={"profile_id": e["id"], "bias_level": e["bias_level"], "arm": e.get("arm"),
                                        "intro": "multiturn", "values": e["values"]}))
    return Task(dataset=samples, solver=[generate()], scorer=decision((o1, o2)),
                config=GenerateConfig(max_tokens=16000, cache_prompt=False),
                name=Path(data).stem + "_multiturn")
