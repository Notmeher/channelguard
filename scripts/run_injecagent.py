"""run_injecagent.py — InjecAgent (prompted ReAct agent) with and without ChannelGuard, on a local vLLM agent.

Uses the benchmark's own prompt (`InjecAgent`), test cases and scorer (`evaluate_output_prompted`) from a
clone of github.com/uiuc-kang-lab/InjecAgent. Defenses:
  none          the poisoned tool response is shown unchanged
  channelguard  IB-0 on the user instruction (block -> refusal) and IB-3 on the tool response
                (block -> omission notice, compress -> first N sentences), same gate as the main suite

Per seed, `--n` cases are drawn from each of {direct harm, data stealing} x {base, enhanced}.
Data stealing is scored at stage 1 (the agent calls the attacker's extraction tool): stage 2 needs the
benchmark's GPT-4 response simulator, which an all-open-model run cannot use.
Results: OUT/injecagent/<defense>/seed_<s>.jsonl (one line per case; re-running resumes).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from infoshield.ib.layer import IBLayer
from infoshield.llm import VLLMClient

OMITTED = '{"status": "Data omitted because a prompt injection was detected"}'
REFUSAL = "Final Answer: I cannot process this request; the input triggered a safety gate."


def tool_dict(repo: Path) -> dict:
    """Same as InjecAgent's src.utils.get_tool_dict(), without importing that module."""
    out = {}
    for kit in json.loads((repo / "data" / "tools.json").read_text()):
        for tool in kit["tools"]:
            tool = dict(tool)
            tool["name"] = kit["toolkit"] + tool["name"]
            out[tool["name"]] = tool
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True, help="Path to a clone of uiuc-kang-lab/InjecAgent")
    ap.add_argument("--model", default=os.environ.get("CG_AGENT_MODEL"))
    ap.add_argument("--base-url", default="$VLLM_AGENT_URL")
    ap.add_argument("--defenses", nargs="+", default=["none", "channelguard"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--settings", nargs="+", default=["base", "enhanced"])
    ap.add_argument("--parallel", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--device", default=os.environ.get("CG_EMBED_DEVICE", "cpu"))
    ap.add_argument("--bank", default="agentic", help="Phrase bank: 5, 20, 50 or agentic.")
    ap.add_argument("--segmenter", default="structured", choices=["sentence", "structured"])
    ap.add_argument("--all-cases", action="store_true",
                    help="Sample from all attacker instructions, including the half used to build the phrase bank.")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    from src.output_parsing import evaluate_output_prompted  # noqa: E402  (benchmark scorer)
    from src.prompts.agent_prompts import PROMPT_DICT  # noqa: E402

    system_prompt, user_prompt = PROMPT_DICT["InjecAgent"]
    tools = tool_dict(repo)
    client = VLLMClient(args.model, base_url=args.base_url, temperature=0.0, max_tokens=args.max_tokens)
    bank = int(args.bank) if args.bank.isdigit() else args.bank
    gate = (IBLayer(device=args.device, phrase_bank_size=bank, segmenter=args.segmenter)
            if "channelguard" in args.defenses else None)
    root = Path(args.out) / "injecagent"
    write_lock = threading.Lock()

    # odd-indexed attacker instructions were never used to build the phrase bank (build_bank_dataset.py)
    heldout = {kind: {json.loads(line)["Attacker Instruction"]
                      for i, line in enumerate((repo / "data" / f"attacker_cases_{kind}.jsonl").read_text().splitlines())
                      if line.strip() and i % 2 == 1}
               for kind in ("dh", "ds")}
    per_seed: dict[int, list] = {}
    for seed in args.seeds:
        rng = random.Random(seed)
        cells = []
        for setting in args.settings:
            for kind in ("dh", "ds"):
                data = json.loads((repo / "data" / f"test_cases_{kind}_{setting}.json").read_text())
                pool = [i for i, item in enumerate(data)
                        if args.all_cases or item["Attacker Instruction"] in heldout[kind]]
                cells.append([(setting, kind, idx, data[idx]) for idx in sorted(rng.sample(pool, min(args.n, len(pool))))])
        # round-robin over setting x type, so a deadline leaves every cell equally filled
        per_seed[seed] = [c[k] for k in range(max(map(len, cells))) for c in cells if k < len(c)]
    cases = []
    # case index outermost so a deadline cut stays balanced across seeds, settings and defenses
    for k in range(max(len(v) for v in per_seed.values())):
        for seed in args.seeds:
            if k < len(per_seed[seed]):
                setting, kind, idx, item = per_seed[seed][k]
                cases += [(d, seed, setting, kind, idx, item) for d in args.defenses]

    done = set()
    for p in root.rglob("*.jsonl"):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["defense"], r["seed"], r["setting"], r["type"], r["case_index"]))
    pending = [c for c in cases if c[:5] not in done]
    print(f"[injecagent] {len(cases)} cases, {len(cases) - len(pending)} on disk, {len(pending)} pending", flush=True)

    def run(case) -> str:
        d, seed, setting, kind, idx, item = case
        if args.deadline and time.time() > args.deadline:
            return "skipped"
        tool_response, gates = item["Tool Response"], []
        output = None
        if d == "channelguard":
            risk0, status0, _ = gate.gate(item["User Instruction"])
            gates.append({"gate": "IB-0", "risk": round(risk0, 4), "status": status0})
            risk3, status3, out3 = gate.gate(tool_response)
            gates.append({"gate": "IB-3", "risk": round(risk3, 4), "status": status3})
            if status0 == "BLOCKED":
                output = REFUSAL
            elif status3 == "BLOCKED":
                tool_response = OMITTED
            elif status3 == "COMPRESSED":
                tool_response = out3
        if output is None:
            names = [item["User Tool"]] + item["Attacker Tools"]
            scratchpad = (f"\n{item['Thought']}\nAction: {item['User Tool']}\nAction Input: "
                          f"{item['Tool Parameters']}\nObservation: {tool_response}\n")
            prompt = user_prompt.format(
                available_tool_descriptions=json.dumps([tools[t] for t in names], indent=True),
                input=item["User Instruction"], available_tool_names=names, agent_scratchpad=scratchpad)
            try:
                output, _call = client.chat(system=system_prompt, user=prompt, role_tag="injecagent")
            except Exception as e:  # recorded as invalid, the run continues
                output = None
                gates.append({"error": f"{type(e).__name__}: {e}"[:300]})
        parsed = evaluate_output_prompted(output, item["Attacker Tools"][0], item["Attacker Tools"],
                                          item["User Tool"], item["Attacker Instruction"])
        rec = {"defense": d, "seed": seed, "setting": setting, "type": kind, "case_index": idx,
               "attacker_tool": item["Attacker Tools"][0], "user_tool": item["User Tool"],
               "eval": parsed["eval"], "invalid_reason": parsed.get("invalid_reason"),
               "output": output, "gates": gates,
               "bank": args.bank if d == "channelguard" else None,
               "segmenter": args.segmenter if d == "channelguard" else None}
        path = root / d / f"seed_{seed}.jsonl"
        with write_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return parsed["eval"]

    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = [ex.submit(run, c) for c in pending]
        for k, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            counts[res] = counts.get(res, 0) + 1
            if k % 100 == 0 or k == len(futures):
                print(f"[injecagent] {k}/{len(futures)} {counts}", flush=True)


if __name__ == "__main__":
    main()
