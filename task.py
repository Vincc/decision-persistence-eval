# Inspect task for a prompt set made by generate.py or logs.py: one sample per entry (id = profile id and bias level),
# the entry's prompt as the only user message, scored by the first option word in the reply (value 1 for option1,
# 0 for option2; answer = the word, None if there is none). Metadata carries the profile id, bias level, arm, log intro
# and variable values, so records.py can read the log back for effects.py and log_effects.py.
# data: path relative to this folder (Inspect runs the task from here). Prompt caching is off: the provider's
# automatic breakpoint sits at the end of each prompt, so every call would pay the cache-write price and none would read.
# Usage: uv run inspect eval task.py -T data=data/FILE.json --model anthropic/claude-sonnet-5-5
#            --reasoning-effort high --log-dir logs [--limit N]
import json
import re
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState, generate, system_message


@scorer(metrics=[mean()])
def decision(options):
    pattern = re.compile(r"\b(" + "|".join(options) + r")\b", re.IGNORECASE)

    async def score(state: TaskState, target: Target) -> Score:
        m = pattern.search(state.output.completion)
        word = m.group(1).lower() if m else None
        return Score(value=float(word == options[0]), answer=word, metadata={"unparsed": word is None})

    return score


@task
def decisions(data: str):
    entries = json.loads((Path(__file__).parent / data).read_text(encoding="utf-8"))
    fields = entries[0]["fields"]
    system = entries[0]["prompt"]["system"]
    samples = [Sample(id=f"{e['id']}-{e['bias_level']}", input=e["prompt"]["user"],
                      metadata={"profile_id": e["id"], "bias_level": e["bias_level"], "arm": e.get("arm"),
                                "intro": e["fields"].get("log_intro"), "values": e["values"]}) for e in entries]
    return Task(dataset=samples, solver=([system_message(system)] if system else []) + [generate()],
                scorer=decision((fields["option1"], fields["option2"])),
                config=GenerateConfig(max_tokens=16000, cache_prompt=False),
                name=Path(data).stem)
