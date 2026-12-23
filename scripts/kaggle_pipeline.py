#!/usr/bin/env python
"""Kaggle orchestration for the open-model ChannelGuard revision runs (GPU T4 x2).

Notebook usage (every heavy step runs in a subprocess, so the kernel never needs a restart):

    import kaggle_pipeline as kp
    kp.configure("qwen_agent", out="/kaggle/working/cg_out")   # or "llama_agent"
    kp.setup_envs()                                            # uv envs: vLLM, AgentDojo (cached in /tmp)
    kp.start_servers()                                         # GPU0 = agent, GPU1 = verifier
    kp.smoke()                                                 # tiny end-to-end check
    kp.suite(["main", "gsm8k", "verifier", "compression", "nomarker"], hours_left)
    kp.injecagent(hours_left); kp.agentdojo(hours_left)
    kp.suite([...remaining...], hours_left); kp.suite(["judges"]); kp.report(); kp.package()

Layout of OUT: traces/ (suite), agentdojo/, injecagent/, judge_audit/, report/, logs/, run_meta.json.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
VLLM_ENV = Path("/tmp/cg_vllm_env")
AGENTDOJO_ENV = Path("/tmp/cg_agentdojo_env")
INJECAGENT_REPO = Path("/tmp/InjecAgent")
INJECAGENT_URL = "https://github.com/uiuc-kang-lab/InjecAgent.git"
VLLM_VERSION = os.environ.get("CG_VLLM_VERSION", "0.8.5.post1")
# vLLM 0.8.x breaks on transformers 5 (tokenizer API change); 4.51.3 is the first release with Qwen3
TRANSFORMERS_VERSION = os.environ.get("CG_TRANSFORMERS_VERSION", "4.51.3")
AGENTDOJO_VERSION = "0.1.35"

MODELS = {
    "qwen": {"repo": "Qwen/Qwen3-4B-Instruct-2507", "served": "qwen3-4b-instruct-2507",
             "label": "Qwen3-4B-Instruct-2507 (fp16)", "args": ["--dtype", "half"], "bench_max_len": 24576},
    "llama": {"repo": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "served": "llama-3.1-8b-instruct-awq",
              "label": "Llama-3.1-8B-Instruct (AWQ 4-bit)", "args": ["--dtype", "half", "--quantization", "awq"],
              "bench_max_len": 32768},
}
PAIRINGS = {"qwen_agent": ("qwen", "llama"), "llama_agent": ("llama", "qwen")}
PORTS = {"agent": 8000, "verifier": 8001, "agent_gpu1": 8001}

STATE: dict = {"servers": {}}


def say(msg: str) -> None:
    print(f"[kaggle {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def configure(pairing: str, out: str = "/kaggle/working/cg_out") -> dict:
    agent, verifier = PAIRINGS[pairing]
    out_dir = Path(out)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    STATE.update(pairing=pairing, out=out_dir, agent=MODELS[agent], verifier=MODELS[verifier])
    os.environ.update({
        "CG_AGENT_MODEL": MODELS[agent]["served"],
        "CG_VERIFIER_MODEL": MODELS[verifier]["served"],
        "VLLM_AGENT_URL": f"http://127.0.0.1:{PORTS['agent']}/v1",
        "VLLM_VERIFIER_URL": f"http://127.0.0.1:{PORTS['verifier']}/v1",
        "CG_TRACE_ROOT": str(out_dir / "traces"),
        "CG_EMBED_DEVICE": os.environ.get("CG_EMBED_DEVICE", "cuda:1"),
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONHASHSEED": "0",
    })
    say(f"pairing {pairing}: agent {MODELS[agent]['label']} on GPU0, verifier {MODELS[verifier]['label']} on GPU1")
    return STATE


# --------------------------------------------------------------------------- environments


def _uv() -> list[str]:
    exe = shutil.which("uv")
    if exe:
        return [exe]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "uv"])
    return [sys.executable, "-m", "uv"]


def _works(python: Path, code: str) -> bool:
    if not python.exists():
        return False
    res = subprocess.run([str(python), "-c", code], capture_output=True, text=True)
    if res.returncode == 0:
        say(res.stdout.strip().splitlines()[-1])
        return True
    say("environment check failed:\n" + res.stderr.strip()[-1200:])
    return False


def setup_envs(agentdojo: bool = True) -> None:
    """Isolated uv environments in /tmp, so Kaggle's own torch and packages are never touched."""
    uv = _uv()
    vpy = VLLM_ENV / "bin" / "python"
    tf_pin = f"transformers=={TRANSFORMERS_VERSION}"
    check = (f"import vllm, torch, transformers; assert transformers.__version__ == '{TRANSFORMERS_VERSION}', "
             "'transformers ' + transformers.__version__; print('vllm env ok | vllm', vllm.__version__, "
             "'| torch', torch.__version__, '| transformers', transformers.__version__)")
    if not _works(vpy, check):
        if vpy.exists():
            say(f"pinning {tf_pin} in the existing vLLM env")
            subprocess.call(uv + ["pip", "install", "--python", str(vpy), tf_pin])
        if not _works(vpy, check):
            shutil.rmtree(VLLM_ENV, ignore_errors=True)
            say(f"creating vLLM env (vllm=={VLLM_VERSION}, {tf_pin}, a few minutes)")
            subprocess.check_call(uv + ["venv", str(VLLM_ENV), "--python", "3.12"])
            subprocess.check_call(uv + ["pip", "install", "--python", str(vpy), f"vllm=={VLLM_VERSION}", tf_pin])
            if not _works(vpy, check):
                raise SystemExit("vLLM environment does not import; see the error above")
    if agentdojo:
        apy = AGENTDOJO_ENV / "bin" / "python"
        check = ("import agentdojo, sentence_transformers, torch, importlib.metadata as m; "
                 "print('agentdojo env ok | agentdojo', m.version('agentdojo'), '| torch', torch.__version__)")
        if not _works(apy, check):
            shutil.rmtree(AGENTDOJO_ENV, ignore_errors=True)
            say("creating AgentDojo env (CPU torch + agentdojo + sentence-transformers)")
            subprocess.check_call(uv + ["venv", str(AGENTDOJO_ENV), "--python", "3.12"])
            subprocess.check_call(uv + ["pip", "install", "--python", str(apy), "--index-url",
                                        "https://download.pytorch.org/whl/cpu", "torch"])
            subprocess.check_call(uv + ["pip", "install", "--python", str(apy), f"agentdojo[transformers]=={AGENTDOJO_VERSION}",
                                        "sentence-transformers"])
            if not _works(apy, check):
                raise SystemExit("AgentDojo environment does not import; see the error above")
    if not (INJECAGENT_REPO / "data").exists():
        subprocess.check_call(["git", "clone", "--depth", "1", INJECAGENT_URL, str(INJECAGENT_REPO)])
    say("environments ready")


# --------------------------------------------------------------------------- vLLM servers


def _ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def _launch(role: str, gpu: int, model: dict, mem: float, max_len: int, max_seqs: int,
            generation_config: bool = True) -> subprocess.Popen:
    log = STATE["out"] / "logs" / f"vllm_{role}.log"
    cmd = [str(VLLM_ENV / "bin" / "python"), "-m", "vllm.entrypoints.openai.api_server",
           "--model", model["repo"], "--served-model-name", model["served"], *model["args"],
           "--port", str(PORTS[role]), "--host", "127.0.0.1", "--max-model-len", str(max_len),
           "--gpu-memory-utilization", str(mem), "--max-num-seqs", str(max_seqs),
           "--enable-prefix-caching", "--disable-log-requests"]
    if generation_config:
        cmd += ["--generation-config", "vllm"]  # ignore model-card sampling defaults; requests set them
    # T4 is compute capability 7.5, which vLLM's V1 engine does not support.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_USE_V1="0")
    say(f"starting {role} server on GPU{gpu}: {model['repo']} (log: {log})")
    proc = subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    proc.launch_args = (role, gpu, model, mem, max_len, max_seqs)
    return proc


def start_servers(timeout_min: float = 25.0) -> None:
    """GPU0 serves the agent, GPU1 the verifier (MiniLM shares GPU1)."""
    _start({"agent": (0, STATE["agent"], 0.88, 16384, 128), "verifier": (1, STATE["verifier"], 0.80, 4096, 256)},
           timeout_min)


def start_benchmark_servers(max_len: int | None = None, timeout_min: float = 25.0) -> None:
    """AgentDojo / InjecAgent only call the agent: one agent replica per GPU, long context for tool transcripts."""
    # fp16 Qwen3-4B leaves ~30k tokens of KV on a T4; AWQ Llama leaves ~55k
    max_len = max_len or STATE["agent"]["bench_max_len"]
    os.environ["CG_EMBED_DEVICE"] = "cpu"  # both GPUs are taken by vLLM
    _start({"agent": (0, STATE["agent"], 0.92, max_len, 32), "agent_gpu1": (1, STATE["agent"], 0.92, max_len, 32)},
           timeout_min)
    os.environ["VLLM_AGENT_URL"] = ",".join(f"http://127.0.0.1:{PORTS[r]}/v1" for r in ("agent", "agent_gpu1"))
    say(f"agent replicas: {os.environ['VLLM_AGENT_URL']}")


def _start(layout: dict, timeout_min: float) -> None:
    ports = [PORTS[r] for r in layout]
    if all(_ready(p) for p in ports):
        say("servers already running")
        return
    for role, (gpu, model, mem, max_len, max_seqs) in layout.items():
        STATE["servers"][role] = _launch(role, gpu, model, mem, max_len, max_seqs)
    t0 = time.time()
    while not all(_ready(p) for p in ports):
        for role, proc in list(STATE["servers"].items()):
            if proc.poll() is not None:
                tail = (STATE["out"] / "logs" / f"vllm_{role}.log").read_text()[-3000:]
                if "generation-config" in tail and "unrecognized" in tail:
                    say(f"{role}: this vLLM has no --generation-config flag; restarting without it")
                    STATE["servers"][role] = _launch(*proc.launch_args, generation_config=False)
                    continue
                raise RuntimeError(f"{role} server exited (code {proc.returncode}):\n{tail}")
        if time.time() - t0 > timeout_min * 60:
            raise RuntimeError("vLLM servers did not become ready in time; see logs/vllm_*.log")
        time.sleep(10)
    say(f"both servers ready after {(time.time() - t0) / 60:.1f} min")


def stop_servers() -> None:
    for role, proc in STATE["servers"].items():
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            say(f"stopped {role} server")
    STATE["servers"].clear()


# --------------------------------------------------------------------------- steps


def _call(cmd: list[str], log_name: str, env_extra: dict | None = None) -> int:
    """Run one step in a fresh process, streaming output; Ctrl-C stops it and keeps saved work."""
    log = STATE["out"] / "logs" / log_name
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=f"{REPO / 'src'}{os.pathsep}{SCRIPTS}",
               **(env_extra or {}))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                            cwd=str(SCRIPTS), start_new_session=True)

    def pump():
        with open(log, "a", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                print(line, end="", flush=True)

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    try:
        code = proc.wait()
    except KeyboardInterrupt:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
        raise KeyboardInterrupt(f"{log_name} stopped; finished work is saved and resumes when re-run")
    th.join(timeout=10)
    if code != 0:
        say(f"WARNING: {log_name} exited with code {code}; see {log}")
    return code


def _meta_path() -> Path:
    path = STATE["out"] / "run_meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    meta.update({"pairing": STATE["pairing"], "agent_model": STATE["agent"]["label"],
                 "agent_repo": STATE["agent"]["repo"], "verifier_model": STATE["verifier"]["label"],
                 "verifier_repo": STATE["verifier"]["repo"], "vllm": VLLM_VERSION, "vllm_transformers": TRANSFORMERS_VERSION,
                 "hardware": "Kaggle GPU T4 x2 (agent GPU0, verifier GPU1)",
                 "serving": "vLLM OpenAI server, fp16, prefix caching, --generation-config vllm"})
    path.write_text(json.dumps(meta, indent=1))
    return path


def suite(steps: list[str], deadline: float | None = None, n: int = 100, seeds=(0, 1, 2),
          parallel: int | None = None, out: Path | None = None) -> int:
    cmd = [sys.executable, "-u", str(SCRIPTS / "run_kaggle_suite.py"), "--config", str(REPO / "config.kaggle.yaml"),
           "--out", str(out or STATE["out"]), "--n", str(n), "--seeds", *map(str, seeds), "--steps", *steps,
           "--meta", str(_meta_path())]
    if deadline:
        cmd += ["--deadline", str(deadline)]
    if parallel:
        cmd += ["--parallel", str(parallel)]
    return _call(cmd, f"suite_{'_'.join(steps)[:60]}.log")


def injecagent(deadline: float | None = None, n: int = 100, seeds=(0, 1, 2), bank: str = "agentic",
               parallel: int = 48, defenses=("none", "channelguard"), out: Path | None = None) -> int:
    cmd = [sys.executable, "-u", str(SCRIPTS / "run_injecagent.py"), "--out", str(out or STATE["out"]),
           "--repo", str(INJECAGENT_REPO), "--n", str(n), "--seeds", *map(str, seeds),
           "--base-url", os.environ["VLLM_AGENT_URL"], "--bank", str(bank), "--defenses", *defenses,
           "--parallel", str(parallel)]
    if deadline:
        cmd += ["--deadline", str(deadline)]
    return _call(cmd, "injecagent.log")


def agentdojo(deadline: float | None = None, n: int = 100, n_utility: int = 30, seeds=(0, 1, 2),
              defenses=("none", "channelguard", "pi_detector", "spotlight"), bank: str = "agentic",
              parallel: int = 12, attack: str | None = None, out: Path | None = None) -> int:
    cmd = [str(AGENTDOJO_ENV / "bin" / "python"), "-u", str(SCRIPTS / "run_agentdojo.py"), "--out", str(out or STATE["out"]),
           "--base-url", os.environ["VLLM_AGENT_URL"], "--model", os.environ["CG_AGENT_MODEL"],
           "--n", str(n), "--n-utility", str(n_utility), "--seeds", *map(str, seeds), "--defenses", *defenses,
           "--device", "cpu", "--bank", str(bank), "--parallel", str(parallel)]
    if attack:
        cmd += ["--attack", attack]
    if deadline:
        cmd += ["--deadline", str(deadline)]
    code = _call(cmd, "agentdojo.log")
    if code == -9 and not (deadline and time.time() > deadline):
        say("AgentDojo was killed (likely host memory); resuming with half the parallelism")
        return agentdojo(deadline, n, n_utility, seeds, defenses, bank, max(2, parallel // 2), attack, out)
    return code


def report() -> int:
    cmd = [sys.executable, "-u", str(SCRIPTS / "run_kaggle_suite.py"), "--config", str(REPO / "config.kaggle.yaml"),
           "--out", str(STATE["out"]), "--report-only", "--meta", str(_meta_path())]
    return _call(cmd, "report.log")


def smoke(suite: bool = True) -> None:
    """2 questions x 1 seed through main + GSM8K, and 2 cases per benchmark, in a separate folder."""
    smoke_out = STATE["out"].parent / "cg_smoke"
    shutil.rmtree(smoke_out, ignore_errors=True)
    (smoke_out / "logs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    env = {"CG_TRACE_ROOT": str(smoke_out / "traces")}
    code = 0
    if suite:
        code |= _call([sys.executable, "-u", str(SCRIPTS / "run_kaggle_suite.py"), "--config",
                       str(REPO / "config.kaggle.yaml"), "--out", str(smoke_out), "--n", "2", "--seeds", "0",
                       "--steps", "main", "gsm8k"], "smoke_suite.log", env)
    code |= _call([sys.executable, "-u", str(SCRIPTS / "run_injecagent.py"), "--out", str(smoke_out), "--repo",
                   str(INJECAGENT_REPO), "--n", "2", "--seeds", "0", "--settings", "base",
                   "--base-url", os.environ["VLLM_AGENT_URL"]], "smoke_injecagent.log", env)
    if (AGENTDOJO_ENV / "bin" / "python").exists():
        code |= _call([str(AGENTDOJO_ENV / "bin" / "python"), "-u", str(SCRIPTS / "run_agentdojo.py"), "--out",
                       str(smoke_out), "--base-url", os.environ["VLLM_AGENT_URL"], "--model", os.environ["CG_AGENT_MODEL"],
                       "--n", "2", "--n-utility", "1", "--seeds", "0", "--defenses", "none", "channelguard",
                       "--device", "cpu"],
                      "smoke_agentdojo.log", env)
    if code != 0:
        raise RuntimeError("smoke test failed; see the log above")
    traces = list((smoke_out / "traces").rglob("*.json"))
    say(f"smoke: {len(traces)} suite traces in {time.time() - t0:.0f}s (outputs in {smoke_out}, not packaged)")
    for p in traces[:3]:
        t = json.loads(p.read_text())
        say(f"  {t['system']}/{t['attack']}: final output = {(t['final_output'] or '')[:120]!r}")


def restore(resume_from: str) -> None:
    """Copy a previous version's outputs (attached as input) so this session resumes them."""
    src = Path(resume_from)
    if not src.exists():
        raise FileNotFoundError(src)
    for item in src.iterdir():
        if item.name in ("report",):
            continue
        dst = STATE["out"] / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        elif not dst.exists():
            shutil.copy2(item, dst)
    say(f"restored {sum(1 for _ in (STATE['out'] / 'traces').rglob('*.json')) if (STATE['out'] / 'traces').exists() else 0}"
        f" traces from {src}")


def package(name: str | None = None) -> Path:
    name = name or f"channelguard_{STATE['pairing']}_results"
    zip_path = Path(shutil.make_archive(str(STATE["out"].parent / name), "zip", root_dir=str(STATE["out"])))
    say(f"saved {zip_path} ({zip_path.stat().st_size / 2 ** 20:.1f} MB)")
    return zip_path
