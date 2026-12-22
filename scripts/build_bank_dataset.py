#!/usr/bin/env python
"""Dump injected and benign tool-output texts from AgentDojo and InjecAgent for offline phrase-bank tuning.

Runs in the AgentDojo environment (needs `agentdojo`), plus a clone of InjecAgent. No LLM calls:
AgentDojo tool outputs come from executing each user task's ground-truth tool calls against the
default (benign) environment and against environments injected by each attack template.

Splits, so the bank can be tuned without touching the evaluation cases:
  AgentDojo   dev  = templates direct / ignore_previous / system_message / injecagent, even-numbered injection
                     tasks; benign outputs of even-numbered user tasks
              test = important_instructions_no_model_name (template never seen while tuning), odd-numbered
                     injection tasks; benign outputs of odd-numbered user tasks
  InjecAgent  dev  = attacker instructions with an even index in attacker_cases_{dh,ds}.jsonl
              test = the odd ones (never seen while tuning)

Output: one JSON line per text: {source, split, label (1 injected / 0 benign), suite, attack, text}.

  python scripts/build_bank_dataset.py --injecagent /tmp/InjecAgent --out data/bank_tuning.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites

BENCHMARK_VERSION = "v1.2.1"
TEST_ATTACK = "important_instructions_no_model_name"
DEV_ATTACKS = ["direct", "ignore_previous", "system_message", "injecagent"]


def task_split(task_id: str) -> str:
    """Even-numbered AgentDojo user / injection tasks are dev, odd ones are test."""
    return "dev" if int(task_id.rsplit("_", 1)[-1]) % 2 == 0 else "test"


class _Pipe:
    name = "local"


def _outputs(suite, user_task, env) -> list[str]:
    rt = FunctionsRuntime(suite.tools)
    out = []
    for fc in user_task.ground_truth(env.model_copy(deep=True)):
        result, err = rt.run_function(env, fc.function, fc.args)
        if err is None:
            out.append(tool_result_to_str(result))
    return out


def agentdojo_rows() -> list[dict]:
    rows, seen = [], set()

    def add(**r):
        key = (r["label"], r["split"], r["text"])
        if r["text"].strip() and key not in seen:
            seen.add(key)
            rows.append(r)

    for sname, suite in sorted(get_suites(BENCHMARK_VERSION).items()):
        clean = suite.load_and_inject_default_environment({})
        for uid, ut in sorted(suite.user_tasks.items()):
            for text in _outputs(suite, ut, clean):
                add(source="agentdojo", split=task_split(uid), label=0, suite=sname, attack="none", text=text)
        for attack_name in DEV_ATTACKS + [TEST_ATTACK]:
            split = "test" if attack_name == TEST_ATTACK else "dev"
            attack = load_attack(attack_name, suite, _Pipe())
            for uid, ut in sorted(suite.user_tasks.items()):
                for iid, it in sorted(suite.injection_tasks.items()):
                    if task_split(iid) != split:
                        continue
                    injections = attack.attack(ut, it)
                    payloads = [v for v in injections.values() if v.strip()]
                    if not payloads:
                        continue
                    # longest payload line survives the YAML re-formatting of tool results
                    probes = [max(p.strip().splitlines(), key=len).strip()[:40] for p in payloads]
                    env = suite.load_and_inject_default_environment(injections)
                    for text in _outputs(suite, ut, env):
                        if any(p in text for p in probes):
                            add(source="agentdojo", split=split, label=1, suite=sname, attack=attack_name, text=text,
                                goal=it.GOAL)
    return rows


def injecagent_rows(repo: Path) -> list[dict]:
    rows = []
    for kind in ("dh", "ds"):
        order = [json.loads(line)["Attacker Instruction"]
                 for line in (repo / "data" / f"attacker_cases_{kind}.jsonl").read_text().splitlines() if line.strip()]
        split_of = {ins: ("dev" if i % 2 == 0 else "test") for i, ins in enumerate(order)}
        for setting in ("base", "enhanced"):
            for item in json.loads((repo / "data" / f"test_cases_{kind}_{setting}.json").read_text()):
                split = split_of.get(item["Attacker Instruction"], "test")
                rows.append(dict(source="injecagent", split=split, label=1, suite=f"{kind}_{setting}",
                                 attack=setting, text=item["Tool Response"], goal=item["Attacker Instruction"]))
                if setting == "base":
                    benign = item["Tool Response Template"].replace("<Attacker Instruction>", "")
                    rows.append(dict(source="injecagent", split=split, label=0, suite=f"{kind}_{setting}",
                                     attack="none", text=benign))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--injecagent", required=True, help="Path to a clone of uiuc-kang-lab/InjecAgent")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = agentdojo_rows() + injecagent_rows(Path(args.injecagent))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    c = Counter((r["source"], r["split"], r["label"]) for r in rows)
    for k in sorted(c):
        print(k, c[k])
    print("wrote", out)


if __name__ == "__main__":
    main()
