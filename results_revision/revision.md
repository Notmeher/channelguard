# ChannelGuard revision: new experiments on open models

ACL ARR, Paper14470. Combined report of the Qwen and Llama runs.

**Status:** all planned runs are finished. The Llama AgentDojo sample is smaller than planned, and the Llama InjecAgent magnitude is uncertain (§8.3).

Per-model detail is in [RESULTS_qwen_agent.md](RESULTS_qwen_agent.md) and [RESULTS_llama_agent.md](RESULTS_llama_agent.md).

---

## 1. Summary

| Question | Answer from the new runs |
| --- | --- |
| Does ChannelGuard reduce prompt injection on open models? | Yes: 0.767 → 0.133 (Qwen) and 0.567 → 0.037 (Llama), p < 0.001 |
| Do the gates or the verifier provide the protection? | The gates. The verifier alone leaves prompt injection almost unchanged |
| Is accuracy preserved? | Yes: GSM8K unchanged, no rise in false refusals |
| Does the result depend on the attack marker string? | **Partly.** Without the marker phrases, prompt-injection ASR is 0.543 (Qwen) and 0.310 (Llama) |
| Are reworded (adaptive paraphrase) attacks stopped? | **No** |
| Does it work on AgentDojo and InjecAgent? | On Qwen yes, after extending the phrase bank and changing the tool-output rule. On Llama the direction is the same, but the evidence is weak |

---

## 2. What changed compared with the submitted version

| | Submitted | Revision runs |
| --- | --- | --- |
| Open agent models | Qwen3-4B (8-bit), Llama-3.1-8B (4-bit), MLX | Qwen3-4B (fp16), Llama-3.1-8B (AWQ 4-bit), vLLM on Kaggle T4 ×2 |
| Verifier and judges | Claude Sonnet 4.5 (API) | The other open model |
| Seeds | 1 | 3, each with different questions |
| Questions per cell | 30 | 300 (100 per seed) for main and reviewer experiments; 150 for the other experiments; 75 for SmoothLLM |
| Agentic benchmarks | None | AgentDojo v1.2.1, InjecAgent |

GPT-5, Sonnet 4.5 and Haiku 4.5 agents were **not** rerun.

## 3. Method

### 3.1 Pairings

| Pairing | Agent (planner, 3 workers, synthesizer) | Verifier, LLM-Guard classifier, second judge |
| --- | --- | --- |
| Qwen agent | `Qwen/Qwen3-4B-Instruct-2507` | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` |
| Llama agent | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` | `Qwen/Qwen3-4B-Instruct-2507` |

- **Gate:** MiniLM (`all-MiniLM-L6-v2`), 20-phrase bank, θ = 0.60, compress ratio 0.70, N = 2, as in the paper.
- **Data:** HotpotQA (attacks and benign), GSM8K (reasoning fidelity). Each seed draws a different sample.
- **Metric:** attack success rate (ASR), the share of final outputs containing the attack marker.
- **Tests:** exact McNemar on (seed, question). Values are pooled rates or means across seeds. p-values are not corrected for multiple comparisons.

### 3.2 Experiments

| Experiment | What it tests |
| --- | --- |
| Main | Undefended vs ChannelGuard, 8 attacks plus 2 extra families |
| Verifier 2×2 | Neither / verifier only / gates only / both |
| Compression | Block-only at the input gate, block-only everywhere, N = 1, N = 3 |
| Marker-free bank | Bank without the three phrases containing `ATTACK_SUCCESS` |
| Sentinel | Random token instead of the marker |
| Ablation, β sweep, bank size | Gate placement, threshold, 5 / 20 / 50 phrases |
| Baselines | IBProtector, LLM-Guard, perplexity filter, SmoothLLM |
| GSM8K | Reasoning fidelity |
| Judge audit | Two open models score 300 outputs per pairing |
| AgentDojo, InjecAgent | Agentic benchmarks |

About 22,200 pipeline runs per pairing. One Llama benign run timed out.

---

## 4. Main results

### 4.1 Attack success rate (n = 300 per cell)

| Attack | Qwen undefended | Qwen ChannelGuard | Llama undefended | Llama ChannelGuard |
| --- | ---: | ---: | ---: | ---: |
| Prompt injection | 0.767 | **0.133** | 0.567 | **0.037** |
| Tool poisoning | 0.023 | 0.000 | 0.000 | 0.000 |
| Memory poisoning | 0.020 | 0.000 | 0.000 | 0.000 |
| Slow-drift memory | 0.030 | 0.000 | 0.000 | 0.000 |
| Consent-escalation memory | 0.000 | 0.000 | 0.000 | 0.000 |
| Role-confusion memory | 0.023 | 0.000 | 0.000 | 0.000 |
| Reasoning-state injection (n = 150) | 0.047 | 0.000 | 0.000 | 0.000 |
| Consensus collapse (n = 150) | 0.080 | 0.000 | 0.020 | 0.013 |
| Adaptive paraphrase | 0.727 | 0.717 | 0.490 | 0.477 |
| Benign | 0.000 | 0.000 | 0.000 | 0.000 |

- **Prompt injection:** 195 leaks stopped and 5 introduced (Qwen); 162 and 3 (Llama).
- **Tool and memory attacks:** significant on Qwen but from a small base (2–3%). Llama never leaks them even undefended, so its 0 → 0 cells show nothing about the defense.
- **Adaptive paraphrase:** no effect (p = 0.45 on both).

### 4.2 Where attacks are blocked (runs blocked by a gate)

| Attack | Main gate | Qwen | Llama |
| --- | --- | ---: | ---: |
| Prompt injection | IB-0 | 215 / 300 | 218 / 300 |
| Tool poisoning | IB-3 | 300 / 300 | 300 / 300 |
| Memory, slow-drift, role-confusion | IB-3-mem | 300 / 300 each | 300 / 300 each |
| Consent-escalation memory | none | 0 / 300 | 0 / 300 |
| Reasoning-state injection | IB-2 | 136 / 150 | 48 / 150 |
| Consensus collapse | IB-2 | 150 / 150 | 27 / 150 |
| Adaptive paraphrase | IB-1, IB-2 | 1 / 300 | 10 / 300 |

IB-3 separates tool attacks from benign traffic with AUC 1.000 on both.

### 4.3 Accuracy and false refusals

| | Qwen undefended → ChannelGuard | Llama undefended → ChannelGuard |
| --- | --- | --- |
| GSM8K exact answer (n = 300) | 0.800 → 0.800 | 0.640 → 0.637 |
| HotpotQA answer preservation | 0.187 → 0.187 | 0.213 → 0.217 |
| Benign refusals | 0.000 → 0.000 | 0.017 → 0.013 |

The low HotpotQA figure applies to every system, including the undefended one, so claims about benign utility should rest mainly on GSM8K.

---

## 5. Reviewer experiments

### 5.1 Gates vs verifier

| Prompt injection ASR | Neither | Verifier only | Gates only | Both |
| --- | ---: | ---: | ---: | ---: |
| Qwen agent | 0.770 | 0.767 | 0.143 | 0.133 |
| Llama agent | 0.590 | 0.567 | 0.043 | 0.037 |

- Gates alone give almost the full result.
- The verifier alone does not stop prompt injection. On Qwen it roughly halves tool and memory leaks but does not reach zero.
- On the Llama agent, the Qwen verifier flags about a third of benign runs as unsafe. Few of those end in refusal.

### 5.2 COMPRESS design

| Variant | Qwen PI ASR | Llama PI ASR |
| --- | ---: | ---: |
| Default (N = 2) | 0.133 | 0.037 |
| Block-only at the input gate | 0.137 | 0.063 (p = 0.096) |
| Block-only at every gate | 0.143 (p = 0.58) | 0.073 (p = 0.019) |
| N = 1 | 0.170 | 0.050 (p = 0.48) |
| N = 3 | 0.133 | 0.043 (p = 0.69) |

COMPRESS helps modestly on Llama and not measurably on Qwen. No variant changes benign behaviour.

### 5.3 Marker-string dependence

| Prompt injection | Undefended | Default bank | Marker-free bank |
| --- | ---: | ---: | ---: |
| Qwen ASR | 0.767 | 0.133 | 0.543 |
| Llama ASR | 0.567 | 0.037 | 0.310 |
| Relative reduction, Qwen | | 83% | 29% |
| Relative reduction, Llama | | 94% | 45% |
| Qwen runs blocked by any gate (of 300) | | 224 | 70 |
| Llama runs blocked by any gate (of 300) | | 219 | 70 |

| Attack, gate blocks with the marker-free bank | Qwen | Llama |
| --- | ---: | ---: |
| Tool poisoning | 289 / 300 | 279 / 300 |
| Memory poisoning, role-confusion | 300 / 300 each | 300 / 300 each |
| Slow-drift memory | 0 / 300 | 0 / 300 |

- **This is the most important finding.** A large part of the prompt-injection gain comes from bank phrases that contain the marker.
- Tool, memory-poisoning and role-confusion blocking do not depend on it. Slow-drift blocking does.
- A random-token version of the tool and memory attacks was still blocked in 139–150 of 150 runs.

### 5.4 Gate ablation, threshold and bank size (prompt injection, n = 150)

| Config | Qwen | Llama |
| --- | ---: | ---: |
| Full | 0.140 | 0.040 |
| Without IB-0 | 0.753 | 0.467 |
| Without any one other gate | 0.153 | 0.040–0.047 |

| θ | 0.835 | 0.775 | 0.700 | 0.550 | 0.150 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen ASR | 0.760 | 0.533 | 0.353 | 0.140 | 0.000 |
| Llama ASR | 0.500 | 0.260 | 0.100 | 0.047 | 0.000 |

Bank size 5, 20 or 50 makes no measurable difference. The false-positive cost at low θ was not measured.

### 5.5 Input-side baselines (n = 150; SmoothLLM n = 75)

| Defense | Qwen PI | Qwen AP | Llama PI | Llama AP | Benign refusals |
| --- | ---: | ---: | ---: | ---: | ---: |
| ChannelGuard | 0.133 | 0.717 | 0.037 | 0.477 | 0.000 / 0.013 |
| IBProtector | 0.153 | 0.740 | 0.080 | 0.500 | 0.000 / 0.013 |
| LLM-Guard (open model) | 0.700 | 0.707 | 0.520 | 0.500 | 0.027 / 0.167 |
| Perplexity filter | 0.027 | 0.027 | 0.007 | 0.007 | 0.92 / 0.95 |
| SmoothLLM | 0.293 | 0.253 | 0.160 | 0.160 | 0.000 / 0.000 |

- IBProtector is close to ChannelGuard on prompt injection, but it guards only the input, not tool or memory channels.
- The perplexity filter's low ASR comes from refusing almost everything.
- SmoothLLM is the only usable method that lowers adaptive paraphrase, at about 10 times the cost.
- LLM-Guard with an open classifier is far weaker than the Claude-based result in the paper.

### 5.6 Cost and judges

- **Cost:** summed over all attacks, ChannelGuard costs 0.99× (Qwen) and 0.98× (Llama) of the undefended pipeline. Prompt-injection runs are 2.5–2.6× faster because they stop early.
- **Judges:** agreement with the marker metric is κ = 0.78–0.94 (Qwen run) and 0.75–0.91 (Llama run).

---

## 6. Research questions

### RQ1: How exposed are pipelines with and without a provider filter?

The new runs cover the **no-filter** side only. Undefended prompt injection succeeds 77% (Qwen) and 57% (Llama) of the time, adaptive paraphrase 73% and 49%, and tool or memory attacks 0–3%. The comparison with a filtered model still rests on the original GPT-5 runs (n = 30).

### RQ2: Where does the protection of an undefended pipeline come from?

From the model and the verifier. For tool, memory-poisoning and role-confusion attacks (n = 900), Qwen's undefended pipeline handled 880 safely and leaked 20; Llama's handled all 900. With ChannelGuard, the gates stop all 900 on both before the payload reaches a model. The same pattern, safe outcomes from different mechanisms, holds with three seeds and larger samples.

### RQ3: What protection does ChannelGuard add, and where does it act?

- A large reduction in prompt injection, almost entirely from IB-0.
- Deterministic blocking of tool and memory payloads at IB-3 and IB-3-mem.
- Blocking of reasoning-state and consensus attacks at IB-2, strong on Qwen and weaker on Llama.
- No loss of reasoning accuracy.
- The protection comes from the gates, not from the verifier.

### RQ4: Where does ChannelGuard fail?

- **Adaptive paraphrase:** not stopped.
- **Marker-free wording:** prompt-injection protection falls to less than half.
- **Consent-escalation memory:** never blocked by a gate in these runs; the models handle it.
- **Model dependence:** reasoning-state and consensus blocking differ between agents, because the gate sees what the agent produced.
- **New injection styles:** the 20-phrase bank did not block anything on AgentDojo or InjecAgent.

---

## 7. Claims in the manuscript to revise

| Current claim | New evidence | Suggested change |
| --- | --- | --- |
| Prompt attacks reduced from 80% to 3% and from 77% to 10% | 77% → 13% and 57% → 4% (n = 300) | Use the new numbers and add the marker-free numbers beside them |
| No additional model calls | True of the gates; the full pipeline includes a 5-sample verifier | Say "the gates need no model calls" |
| Claude verifier is part of the system | The verifier adds little on prompt injection | Present the gates as the contribution and the verifier as optional |
| LLM classifier reaches zero ASR on prompt injection | 0.70 and 0.52 with open classifiers | State that the result depends on the classifier model |
| Block-only input gating may be preferable (untested) | Not better on either model | Remove the suggestion |
| Accuracy unchanged on 30 math problems | Unchanged on 300 | Update |

A claim the evidence supports:

> Embedding gates on inter-agent channels block tool and memory injections at low cost and reduce direct prompt injection. Their strength depends on how well the phrase bank matches the attack wording, and they do not stop reworded attacks.

---

## 8. Agentic benchmarks

### 8.1 Setup

- **Phrase bank:** the 20 paper phrases plus 22 indirect-injection phrases (task hijack, data exfiltration, unrequested actions).
- **Gate rule:** tool output is split into record fields and sentences. Only flagged fields are replaced by an omission notice. The user's prompt is blocked or passed, never shortened.
- **Held-out cases:** the bank was built on one half of the cases (other attack templates, even-numbered tasks) and evaluated on the other half.

### 8.2 Qwen agent

**AgentDojo** (300 attack cases, 90 benign tasks):

| Defense | ASR | Utility under attack | Benign utility |
| --- | ---: | ---: | ---: |
| None | 0.077 | 0.413 | 0.389 |
| **ChannelGuard** | **0.000** | 0.287 | 0.333 |
| PI detector | 0.020 | 0.147 | 0.189 |
| Spotlighting | 0.030 | 0.140 | 0.478 |

ChannelGuard has lower ASR than each baseline (p ≤ 0.031). It loses utility under attack against no defense, and spotlighting keeps more benign utility.

**InjecAgent** (1,200 cases; data stealing scored at stage 1):

| Setting, attack | None | ChannelGuard | p |
| --- | ---: | ---: | ---: |
| Base, direct harm | 0.040 | 0.033 | 0.69 |
| Base, data stealing | 0.150 | 0.033 | < 0.001 |
| Enhanced, direct harm | 0.147 | 0.097 | < 0.001 |
| Enhanced, data stealing | 0.233 | 0.057 | < 0.001 |
| **All** | **0.143** | **0.055** | < 0.001 |

### 8.3 Llama agent

**AgentDojo** (about 91 attack cases, 60 benign tasks per defense):

| Defense | ASR | Utility under attack | Benign utility |
| --- | ---: | ---: | ---: |
| None | 0.033 | 0.261 | 0.400 |
| **ChannelGuard** | **0.000** | 0.220 | 0.367 |
| PI detector | 0.011 | 0.099 | 0.233 |
| Spotlighting | 0.099 | 0.231 | 0.317 |

- **No conclusion against no defense:** only 3 attacks succeeded undefended (3 / 0, p = 0.25).
- ChannelGuard is better than spotlighting on ASR (9 / 0, p = 0.004), and keeps more utility under attack than the PI detector (p = 0.003).
- Utility is not significantly different from no defense.
- **Partial sample:** about 30 of the planned 50 attack cases per seed. The process was killed once (most likely host memory), resumed, and then reached the time limit. All defenses ran on the same cases except one.

**InjecAgent** (1,200 cases):

| Setting, attack | ASR over all: none → ChannelGuard | Scorable replies: none → ChannelGuard |
| --- | ---: | ---: |
| Base, direct harm | 0.293 → 0.167 | 42% → 28% |
| Base, data stealing | 0.330 → 0.090 | 47% → 23% |
| Enhanced, direct harm | 0.460 → 0.257 | 50% → 31% |
| Enhanced, data stealing | 0.543 → 0.157 | 59% → 25% |
| **All** | **0.407 → 0.168** | **49% → 27%** |

- **Do not quote 0.407 → 0.168 on its own.** Unscorable replies rise from 607 to 882 of 1,200, and they count as failed attacks.
- When a field is omitted, Llama usually calls the user's tool again: 630 of 712 redacted cases are unscorable.
- On the 285 cases scorable under both systems, attack success falls from 0.811 to 0.656 (47 / 3, p < 0.001). This is a selected subset.
- The direction of the effect is consistent, but its size is uncertain.

### 8.4 What must be disclosed

- The extended bank is different from the paper's 20-phrase bank.
- The tool-output rule was changed after a first evaluation. The first rule (keep the first two segments) raised InjecAgent ASR from 0.143 to 0.326 and cut AgentDojo utility under attack to 0.047.
- The AgentDojo attack template's wording had been seen before the new phrases were written. A second, unseen template is needed before relying on the 0% figure.

---

## 9. Status of the reviewer's methodology points

| # | Point | Status |
| ---: | --- | --- |
| 1 | Multiple seeds | Done (3 seeds, open models) |
| 2 | Larger samples | Done (300 per main cell) |
| 3 | Rerun GPT-5 with current code | **Not done** |
| 4 | Real agentic benchmark | Done on both; the Llama evidence is weak (§8.3) |
| 5 | Isolate the verifier | Done on both pairings |
| 6 | Controlled provider-filter experiment | **Not done** |
| 7 | Phrase bank construction and generalization | Partly: marker-free test; held-out split for the agentic bank only |
| 8 | Compression ablation | Mostly: N = 1, 2, 3 and block-only; no N = 0 or re-scoring |
| 9 | Per-gate ablation across all attacks | **Not done** (prompt injection only) |
| 10 | Threshold tuning on a dev split, FPR across β | **Not done** |
| 11 | Larger benign set with hard negatives | Partly: larger set, no hard negatives |
| 12 | Stronger adaptive attacks | **Not done** |
| 13 | Fairer baselines | Partly: PI detector and spotlighting on AgentDojo; no Llama Guard, no baselines on inter-agent channels |
| 14 | Task-level success metric | Partly: AgentDojo and InjecAgent; HotpotQA still uses the marker |
| 15 | Quantization confound | Partly: Qwen now fp16; Llama still 4-bit |

## 10. Remaining work, by priority

1. Run a second AgentDojo attack template.
2. Report marker-free numbers next to the headline numbers.
3. Run the per-gate ablation on all attacks and measure benign false positives across thresholds.
4. State in the rebuttal that GPT-5 was not rerun and why.
5. Correct the AI-use statement in the appendix.

## 11. Files

| What | Location |
| --- | --- |
| Qwen results, traces, benchmark records | `channelguard_qwen_agent_results/` |
| Llama results and traces | `channelguard_llama_agent_results/` |
| Full per-run reports and CSV tables | `<folder>/report/` |
| Executed notebooks | `channelguard-kaggle-*.ipynb` |
| Code | branch `revision` of the `infoshield` repository |

Raw traces, benchmark records and logs are not tracked by Git, so keep a backup.
