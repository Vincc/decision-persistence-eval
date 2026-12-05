# Reads one run's responses as records (id, bias_level, arm, values, decision, response, thinking, model), from a
# run.py JSONL file or an Inspect .eval log written by task.py.
import json
from pathlib import Path


def load(path):
    path = Path(path)
    if path.suffix != ".eval":
        return [json.loads(line) for line in open(path, encoding="utf-8")]
    from inspect_ai.log import read_eval_log

    log = read_eval_log(str(path))
    model = log.eval.model.split("/")[-1]
    return [{"id": s.metadata["profile_id"], "bias_level": s.metadata["bias_level"], "arm": s.metadata["arm"],
             "values": s.metadata["values"], "decision": s.scores["decision"].answer, "response": s.output.completion,
             "thinking": "".join(c.reasoning for c in s.output.message.content if c.type == "reasoning")
             if isinstance(s.output.message.content, list) else "",
             "model": model} for s in log.samples if s.scores]
