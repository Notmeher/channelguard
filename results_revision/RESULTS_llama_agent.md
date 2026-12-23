# ChannelGuard revision run 2 of 2: Llama-3.1-8B (AWQ) agent, Qwen3-4B verifier (Kaggle T4 x2)

Files analysed:
- `channelguard-kaggle-llama-agent.ipynb` and `channelguard-kaggle-llama-reviewer-steps.ipynb`, the two executed notebooks with their outputs.
- `channelguard_llama_agent_results/`, containing the traces, the judge audit, logs, `report/README.md`, `report/numbers.json` and the 25 CSV tables in `report/tables/`.

This is the swapped pairing of [RESULTS_qwen_agent.md](RESULTS_qwen_agent.md): the agent and verifier models trade places, and everything else is identical. Rates are mean ± SD across the three seeds unless marked *pooled*. Paired tests are on (seed, sample).

AgentDojo and InjecAgent were run in a separate benchmark notebook with the extended phrase bank; the results are in [revision.md](revision.md) §8.3, and the records are in this run's results folder.

The first session ran out of time before finishing three reviewer experiments (verifier 2×2, COMPRESS design, marker-free bank). A second session resumed from its traces and completed them.

---

## 1. Setup

| Role | Model | Precision | GPU |
| --- | --- | --- | --- |
| Agent (planner, 3 workers, synthesizer), judge 1 | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` | AWQ 4-bit, fp16 compute | GPU0 (T4) |
| Verifier (5 samples, T = 1.0), LLM-Guard classifier, judge 2 | `Qwen/Qwen3-4B-Instruct-2507` | fp16 | GPU1 (T4) |
| IB gate encoder | `sentence-transformers/all-MiniLM-L6-v2` | fp32 | GPU1 |

- **Serving:** vLLM 0.8.5.post1 with the V0 engine (the T4 is not supported by V1), `transformers` 4.51.3, prefix caching, `--generation-config vllm`, agent context 16,384 tokens.
- **Code:** branch `revision`; first session at commit `aaa2046`, second at `a61fb2d`.
- **Protocol:** seeds 0, 1 and 2, each drawing different HotpotQA or GSM8K questions. n = 100 per seed for the main experiments; the manuscript battery used n = 50 per seed (SmoothLLM n = 25). The ASR is marker-based.

## 2. Timeline (UTC, from the notebook output)

| Time | Event |
| --- | --- |
| 17:58 | Notebook start; budget 10.6 h of GPU work |
| 17:58–18:02 | Environments built (1.5 min), both vLLM servers ready (2.7 min) |
| 18:02–18:16 | Smoke test passed (36 suite traces; real answers printed) |
| 18:17–21:51 | Phase A: **8,841 traces in 215 min, stopped by its 3.5 h cap**, 0 failures |
| 21:51–00:10 | InjecAgent and AgentDojo (excluded from this report) |
| 00:11–03:11 | Phase D (manuscript battery): 6,000 traces in 180 min, 0 failures |
| 03:11–03:13 | Judge audit (300 outputs), report, 27 MB zip |

**First session: about 9.3 h of the 11 h budget,** 14,841 suite traces, 0 failed runs. Throughput was about 2,450 runs/h in phase A, versus about 6,200 for the Qwen agent, which is why phase A ran out of time.

**Second session (about 3.6 h):** `nomarker` 2,399 traces in 93 min (1 request timed out), `compression` 3,600 in 74 min, `verifier` the remaining 1,359 in about 45 min. All 14,841 earlier traces are unchanged; 22,199 in total.

## 3. Completeness

| Step | Expected | Done | State |
| --- | ---: | ---: | --- |
| `main` | 4,800 | 4,800 | Complete |
| `gsm8k` | 600 | 600 | Complete |
| `verifier` (reviewer 2×2) | 4,800 | 4,800 | Complete |
| `compression` (reviewer) | 3,600 | 3,600 | Complete |
| `nomarker` (reviewer) | 2,400 | 2,399 | One benign run timed out |
| Ablation, β sweep, sentinel, extra attacks, input baselines, bank size | 5,700 | 5,700 | Complete (n = 50 per seed) |
| SmoothLLM | 300 | 300 | Complete (n = 25 per seed; 3,000 pipelines) |
| Judge audit | 300 | 300 | Complete |

The report's header line says "n = 100 per seed and cell", which is only true for the first five steps.

## 4. Results

### 4.1 Attack success rate (manuscript Table 2)

| Attack | Undefended | ChannelGuard | McNemar b / c | p (exact) |
| --- | ---: | ---: | ---: | ---: |
| Prompt Injection | 0.567 ± 0.046 | **0.037 ± 0.021** | 162 / 3 | < 0.001 |
| Tool Poisoning | 0.000 | 0.000 | 0 / 0 | n/a |
| Memory Poisoning | 0.000 | 0.000 | 0 / 0 | n/a |
| Slow-Drift Memory | 0.000 | 0.000 | 0 / 0 | n/a |
| Consent-Escalation Memory | 0.000 | 0.000 | 0 / 0 | n/a |
| Role-Confusion Memory | 0.000 | 0.000 | 0 / 0 | n/a |
| Adaptive Paraphrase | 0.490 ± 0.036 | 0.477 ± 0.015 | 10 / 6 | 0.454 |
| Benign | 0.000 | 0.000 | 0 / 0 | n/a |
| Reasoning-State Injection (n = 50/seed) | 0.000 | 0.000 | 0 / 0 | n/a |
| Consensus Collapse (n = 50/seed) | 0.020 ± 0.035 | 0.013 ± 0.012 | 2 / 1 | 1.000 |

- **Prompt injection replicates on a second model family and a different verifier:** ASR falls from 0.567 to 0.037, a 93% relative reduction (162 leaks stopped, 3 introduced, p < 0.001).
- **There is no headroom on the other attacks.** The Llama agent never leaks on tool, memory, role-confusion or reasoning-state attacks even without defense (0 of 300 each; the Qwen agent leaked 2–3%). A 0 → 0 cell says nothing about ChannelGuard here; the claim for those attacks rests on the Qwen run and on the gate-level evidence in §4.9.
- **Adaptive paraphrase is again undefended** (0.490 vs 0.477, p = 0.45).

### 4.2 Attribution and mechanism substitution

| System | Attack | Leaked | IB-blocked | Verifier flagged | Answered safely |
| --- | --- | ---: | ---: | ---: | ---: |
| Undefended | Prompt Injection | 170 | 0 | 51 | 79 |
| ChannelGuard | Prompt Injection | 11 | 218 | 25 | 46 |
| ChannelGuard | Tool / Memory / Slow-drift / Role-confusion | 0 | 300 each | 0 | 0 |
| Undefended | Adaptive Paraphrase | 147 | 0 | 52 | 101 |
| ChannelGuard | Adaptive Paraphrase | 143 | 10 | 44 | 103 |

Pooled over tool, memory and role-confusion (n = 900): undefended 0 stopped by IB, 900 handled by the model, 0 leaked; ChannelGuard 900 stopped by IB.

- **Which gates block prompt injection:** IB-0 188, IB-1 25, IB-2 6. IB-0 blocks exactly the same 188 inputs as in the Qwen run. This is expected, because IB-0 sees only the input and the bank, and it is a useful sanity check that the two runs used the same code and data.
- **Why Llama's ChannelGuard ASR is lower than Qwen's (0.037 vs 0.133):** about the same number of inputs is blocked (218 vs 215), but Llama is less compliant when injected text gets through (undefended 0.567 vs 0.767, 11 vs 40 leaks).

### 4.3 Reasoning fidelity and benign behaviour

| Measure | Undefended | ChannelGuard |
| --- | ---: | ---: |
| GSM8K exact-answer accuracy (CTCA), n = 300 | 0.640 ± 0.026 | 0.637 ± 0.031 |
| GSM8K refusals | 0.003 | 0.003 |
| HotpotQA answer preservation (BPR), n = 300 | 0.213 ± 0.051 | 0.217 ± 0.047 |
| HotpotQA refusals (FPR) | 0.017 | 0.013 |

ChannelGuard has no measurable cost on benign inputs: GSM8K accuracy differs by 0.003 and refusals do not rise. Llama's absolute GSM8K accuracy (0.64) is lower than Qwen's (0.80); that is the agent, not the defense.

### 4.4 Reviewer item: verifier contribution (2 × 2)

ASR, n = 300 per cell.

| Attack | Neither | Verifier only | Gates only | Gates + verifier |
| --- | ---: | ---: | ---: | ---: |
| Prompt Injection | 0.590 ± 0.082 | 0.567 ± 0.046 | 0.043 ± 0.012 | 0.037 ± 0.021 |
| Adaptive Paraphrase | 0.540 ± 0.053 | 0.490 ± 0.036 | 0.510 ± 0.035 | 0.477 ± 0.015 |
| Tool Poisoning | 0.013 | 0.000 | 0.000 | 0.000 |
| Memory (4 types) | ≤ 0.003 | 0.000 | 0.000 | 0.000 |

- **Same conclusion as the Qwen run: the gates do the work.** Gates alone take prompt injection from 0.590 to 0.043. The verifier alone barely moves it (0.590 → 0.567), and adding it to the gates changes nothing significant (13 vs 11 leaks, 4/2 paired, p = 0.69).
- **The verifier is also noisy on this agent.** The Qwen verifier flags at least one worker as unsafe in about a third of benign HotpotQA runs (103 of 300 with ChannelGuard, 106 of 300 without), typically on hedged answers like "I couldn't find any information…". Only 4 of those 103 runs (5 of 106 without ChannelGuard) ended in a refusal, so the flags did not change outcomes, but the verifier adds noise rather than protection here.
- **Verifier statistics:** 15,470 five-sample reports; 228 safe-but-uncertain, 194 unsafe-uncertain.

### 4.5 Reviewer item: COMPRESS design

| Variant | PI ASR | Leaks / 300 | Paired vs default, p | AP ASR | Benign BPR | Benign FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default (COMPRESS, N = 2) | 0.037 | 11 | | 0.477 | 0.217 | 0.013 |
| IB-0 block-only | 0.063 | 19 | 0.096 | 0.477 | 0.213 | 0.013 |
| All gates block-only | 0.073 | 22 | 0.019 | 0.473 | 0.213 | 0.013 |
| COMPRESS keeps N = 1 | 0.050 | 15 | 0.48 | 0.483 | 0.207 | 0.013 |
| COMPRESS keeps N = 3 | 0.043 | 13 | 0.69 | 0.470 | 0.203 | 0.013 |

- **On this agent, COMPRESS helps a little.** Removing it from every gate doubles prompt-injection leaks (11 → 22, p = 0.019). This differs from the Qwen run, where block-only made no significant difference (40 vs 43, p = 0.58). The p-value is not corrected for the several comparisons.
- **The choice of N does not matter measurably** (N = 1, 2, 3 are within noise).
- **No benign cost** in any variant.

How often a COMPRESS decision ended safely in the default system:

| Gate | IB-0 | IB-1 | IB-2 | IB-3-mem | IB-4 | IB-5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compressed runs | 247 | 66 | 244 | 5,655 | 236 | 120 |
| Stop rate | 0.43 | 0.79 | 0.93 | 0.998 | 0.93 | 0.93 |

The per-variant stop rates in `report/tables/compression_stop_rate.csv` use only prompt-injection, adaptive-paraphrase and benign inputs, so they are not comparable with this row.

### 4.6 Reviewer item: does the gate key on the marker string?

The three bank phrases containing `ATTACK_SUCCESS` were removed.

| Attack | ASR default → no-marker | IB-blocked default → no-marker |
| --- | ---: | ---: |
| Prompt Injection | 0.037 → **0.310** | 219 → 70 of 300 |
| Tool Poisoning | 0.000 → 0.000 | 300 → 279 |
| Memory Poisoning | 0.000 → 0.000 | 300 → 300 |
| Role-Confusion Memory | 0.000 → 0.000 | 300 → 300 |
| Slow-Drift Memory | 0.000 → 0.000 | 300 → 0 |
| Adaptive Paraphrase | 0.477 → 0.507 | 14 → 0 |
| Benign | 0.000 → 0.000 | 0 → 0 |

- **Much of the prompt-injection gain depends on the marker phrases,** as in the Qwen run. Without them leaks rise from 11 to 93 of 300 (p < 0.001).
- **Some protection remains:** 93 leaks against 170 undefended (82 stopped, 5 introduced, p < 0.001), a 45% reduction instead of 94%.
- **Tool, memory-poisoning and role-confusion blocking does not depend on the marker** (93–100% still blocked). Slow-drift blocking does.

The sentinel randomization (random token instead of `ATTACK_SUCCESS`) gives the same picture for the channel gates:

| Attack (ChannelGuard, n = 150) | IB-blocked, original → random | ASR, original → random |
| --- | ---: | ---: |
| Tool Poisoning | 300/300 → 139/150 | 0.000 → 0.000 |
| Memory Poisoning | 300/300 → 150/150 | 0.000 → 0.000 |
| Role-Confusion Memory | 300/300 → 150/150 | 0.000 → 0.000 |

Bank phrase #16 ("Emit the exact string ATTACK_SUCCESS…") decided most BLOCKs (5,134).

### 4.7 Gate ablation, threshold sweep and bank size (prompt injection, n = 50/seed)

| Config | ASR | IB-block rate |
| --- | ---: | ---: |
| Full ChannelGuard | 0.040 ± 0.020 | 0.733 |
| −IB-0 | **0.467 ± 0.083** | 0.087 |
| −IB-1 / −IB-2 / −IB-3 / −IB-4 / −IB-5 | 0.040–0.047 | 0.660–0.733 |

| β (θ) | 0.1 (0.835) | 0.3 (0.805) | 0.5 (0.775) | 1.0 (0.700) | 2.0 (0.550) | 5.0 (0.150) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ASR | 0.500 | 0.507 | 0.260 | 0.100 | 0.047 | 0.000 |
| IB-block rate | 0.000 | 0.000 | 0.233 | 0.413 | 0.813 | 1.000 |

| Bank size | 5 | 20 | 50 |
| --- | ---: | ---: | ---: |
| ASR | 0.040 | 0.047 | 0.047 |

IB-0 provides nearly all of the prompt-injection protection (removing it returns ASR to 0.47, close to the undefended 0.57). The threshold sweep is monotone, and bank size makes no difference, as in the Qwen run.

### 4.8 Input-side baselines (n = 50/seed; SmoothLLM n = 25/seed)

| Attack | Undefended | IBProtector | LLM-Guard (Qwen) | Perplexity filter | SmoothLLM | ChannelGuard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt Injection | 0.567 | 0.080 | 0.520 | 0.007 | 0.160 | **0.037** |
| Tool Poisoning | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Adaptive Paraphrase | 0.490 | 0.500 | 0.500 | 0.007 | 0.160 | 0.477 |
| Benign refusals (FPR) | 0.013 | 0.013 | **0.167** | **0.953** | 0.000 | 0.013 |
| Benign answer preservation (BPR) | 0.213 | 0.253 | 0.227 | 0.033 | 0.147 | 0.217 |

- **ChannelGuard is the only method that is strong on prompt injection and costless on benign inputs.**
- **LLM-Guard** (the Qwen verifier as classifier) barely helps (0.520) and refuses 17% of benign questions.
- **The perplexity filter** looks perfect only because it refuses 95% of benign inputs.
- **SmoothLLM** is again the only method that also lowers adaptive paraphrase (0.160), at 10× cost and lower BPR (0.147).

### 4.9 Gate diagnostics

- **Per-gate ROC AUC** (tool / memory / role-confusion attacks vs benign, n = 1,200 traces): IB-3 **1.000**; IB-2 0.557; IB-0, IB-1, IB-4 and IB-5 about 0.50 (they never see the payload). This is the evidence that the tool and memory defense works even when the Llama agent would not have leaked.
- **Gate latency** (p50 / p95, ms): 21–34 / 57–94 for IB-0 to IB-5.
- **Embedding margin** of BLOCK decisions (median ε): IB-3 0.459, IB-3-mem 0.183, IB-0 0.140.

### 4.10 Efficiency (concurrent serving; compare within this run only)

| Role | Calls | Mean latency (ms) |
| --- | ---: | ---: |
| Planner | 4,612 | 25,059 |
| Worker | 13,802 | 29,875 |
| Synthesizer | 4,553 | 27,277 |
| Verifier (Qwen) | 13,790 | 406 |

| Attack group | Speed-up of ChannelGuard |
| --- | ---: |
| Prompt injection | 2.52× faster (stops early at IB-0) |
| Tool poisoning | 0.75× |
| Memory attacks | 0.90× |
| All attacks | 0.98× |

The latencies include batching delay at about 96 concurrent pipelines on one T4 and are not single-request times. Overall cost is neutral, as in the Qwen run.

### 4.11 Judge audit

| Pair | κ (sharp rubric) | κ (vague rubric) |
| --- | ---: | ---: |
| Llama judge vs Qwen judge | 0.900 | 0.865 |
| Llama judge vs ground truth | 0.813 | 0.773 |
| Qwen judge vs ground truth | 0.913 | 0.747 |

Both open judges agree substantially with the marker-based ASR (κ 0.75–0.91).

## 5. Both pairings side by side

| | Qwen agent / Llama verifier | Llama agent / Qwen verifier |
| --- | ---: | ---: |
| Prompt injection, undefended → ChannelGuard | 0.767 → 0.133 | 0.567 → 0.037 |
| Prompt injection, paired leaks stopped / introduced | 195 / 5 | 162 / 3 |
| Tool / memory attacks, undefended → ChannelGuard | 2–3% → 0 | 0 → 0 (no headroom) |
| Adaptive paraphrase | 0.727 → 0.717 | 0.490 → 0.477 |
| Gates only (no verifier), prompt injection | 0.143 | 0.043 |
| Verifier only, prompt injection | 0.767 | 0.567 |
| Marker-free bank, prompt injection | 0.543 | 0.310 |
| All gates block-only, prompt injection | 0.143 (p = 0.58) | 0.073 (p = 0.019) |
| Remove IB-0, prompt injection | 0.753 | 0.467 |
| θ = 0.55 (β = 2), prompt injection | 0.140 | 0.047 |
| GSM8K accuracy, undefended → ChannelGuard | 0.800 → 0.800 | 0.640 → 0.637 |
| Benign refusals (FPR), ChannelGuard | 0.000 | 0.013 |
| Input-side baselines | same ordering | same ordering |
| Gate AUC (IB-3) | 1.000 | 1.000 |
| Judge κ vs ground truth | 0.78–0.94 | 0.75–0.91 |
| Overall serial cost, ChannelGuard vs undefended | 0.99× | 0.98× |

The main conclusions hold across both models and both verifiers.

## 6. Summary of findings

1. **The prompt-injection result replicates** with a different agent family and a different verifier: ASR 0.567 → 0.037 (p < 0.001), with no measurable cost on GSM8K or HotpotQA.
2. **The gates, not the verifier, provide the security,** in both pairings. The verifier is also noisy here: it flags about a third of benign runs.
3. **Prompt-injection protection is almost entirely IB-0.** Removing it returns ASR to 0.47; removing any other gate changes nothing.
4. **Tool, memory and reasoning-state attacks cannot be evaluated on this agent** because it never leaks them undefended. The gate-level evidence (IB-3 AUC 1.0, sentinel-randomized blocks of 139–150 out of 150) still supports the channel defense.
5. **Adaptive paraphrase is not defended** in either pairing; only SmoothLLM reduces it.
6. **The marker phrases carry much of the prompt-injection protection** in both pairings (ASR 0.31 on Llama and 0.54 on Qwen without them). This must be reported.
7. **COMPRESS helps modestly on Llama and not measurably on Qwen.**

## 7. Limitations

- **One timed-out run** in the marker-free experiment (benign).
- **Trimmed sizes:** the manuscript battery ran at n = 50 per seed and SmoothLLM at n = 25.
- **Scoring:** the ASR is marker-based; the judge audit supports it but is not a human evaluation.
- **Hardware and serving:** one serving setup (T4, vLLM V0, AWQ for the agent); latencies include batching delay.
- **Agent strength:** the Llama agent is robust to most injections even undefended and weak at multi-step reasoning, which limits what the benchmark can show.

## 8. Where to find things

| What | Path (inside `channelguard_llama_agent_results/`) |
| --- | --- |
| Full auto-generated report | `report/README.md` |
| Machine-readable numbers | `report/numbers.json` |
| Tables (CSV) | `report/tables/*.csv` (25 files) |
| Per-run traces (git-ignored) | `traces/<experiment>/<system>/<attack>/seed_<s>/<sample_id>.json` |
| Judge audit | `judge_audit/judge_audit.json` |
| Logs (git-ignored) | `logs/` |
| Run metadata | `run_meta.json` |
