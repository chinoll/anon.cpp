#!/usr/bin/env python3
"""
Cross-platform (Linux & Windows) Environment, GPU PyTorch & Reference Engine Probe
for the anon.cpp Optimization Skill.
Zero external dependencies (Python 3 stdlib only) — safe to run with bare system Python.

Usage:
  Linux/macOS: python3 docs/optimization_skill/scripts/probe_env.py [--model-dir <DIR>] [--json]
  Windows:     python  docs/optimization_skill/scripts/probe_env.py [--model-dir <DIR>] [--json]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any


IS_WINDOWS = (os.name == "nt")

PROBE_SNIPPET = r"""
import importlib.util, json, sys
out = {
    "executable": sys.executable,
    "python_version": ".".join(map(str, sys.version_info[:3])),
    "torch": None,
    "torch_cuda": None,
    "cuda_available": False,
    "cuda_device_count": 0,
    "packages": {},
}
try:
    import torch
    out["torch"] = getattr(torch, "__version__", "unknown")
    out["torch_cuda"] = getattr(torch.version, "cuda", None)
    try:
        out["cuda_available"] = bool(torch.cuda.is_available())
        if out["cuda_available"]:
            out["cuda_device_count"] = int(torch.cuda.device_count())
    except Exception:
        out["cuda_available"] = False
except Exception:
    pass

for pkg in ("transformers", "safetensors", "accelerate", "flashinfer", "vllm", "sglang"):
    try:
        spec = importlib.util.find_spec(pkg)
        if spec is not None and (spec.origin is not None or spec.submodule_search_locations):
            ver = None
            try:
                from importlib.metadata import version as _ver
                ver = _ver(pkg)
            except Exception:
                ver = None
            if ver is not None or spec.origin is not None:
                out["packages"][pkg] = ver if ver is not None else "installed"
    except Exception:
        pass

print(json.dumps(out))
"""


def run_cmd(cmd: list[str], timeout: float = 6.0, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except Exception as exc:
        return -1, "", str(exc)


def find_nvidia_smi() -> str | None:
    smi = shutil.which("nvidia-smi")
    if smi:
        return smi
    if IS_WINDOWS:
        for cand in (
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ):
            if os.path.isfile(cand):
                return cand
    return None


def probe_gpus() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": sys.platform,
        "driver_version": None,
        "cuda_version": None,
        "gpus": [],
        "free_gpu_ids": [],
    }
    smi = find_nvidia_smi()
    if not smi:
        return info

    rc, out, _ = run_cmd([smi], timeout=5.0)
    if rc == 0:
        m_drv = re.search(r"Driver Version:\s*([0-9.]+)", out)
        m_cu = re.search(r"CUDA Version:\s*([0-9.]+)", out)
        if m_drv:
            info["driver_version"] = m_drv.group(1)
        if m_cu:
            info["cuda_version"] = m_cu.group(1)

    rc, out, _ = run_cmd(
        [
            smi,
            "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        timeout=5.0,
    )
    if rc != 0:
        return info

    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            tot = int(float(parts[2]))
            used = int(float(parts[3]))
            free = int(float(parts[4]))
            util = int(float(parts[5]))
        except ValueError:
            continue
        is_free = (used < 1024 and util < 15) or (free > 0.85 * tot and util < 15)
        info["gpus"].append(
            {
                "index": idx,
                "name": name,
                "total_mib": tot,
                "used_mib": used,
                "free_mib": free,
                "util_pct": util,
                "is_free": is_free,
            }
        )
        if is_free:
            info["free_gpu_ids"].append(idx)
    return info


def _is_windows_store_stub(path: str) -> bool:
    if not IS_WINDOWS:
        return False
    low = path.lower().replace("/", "\\")
    return "\\microsoft\\windowsapps\\" in low


def _is_venv_or_conda_prefix(prefix: Path) -> bool:
    return (prefix / "pyvenv.cfg").exists() or (prefix / "conda-meta").is_dir()


def discover_python_candidates() -> list[str]:
    raw: list[str] = []
    if sys.executable:
        raw.append(sys.executable)

    # 1. PATH & platform launchers
    if IS_WINDOWS:
        for name in ("python.exe", "python3.exe"):
            rc, out, _ = run_cmd(["where", name], timeout=3.0)
            if rc == 0:
                raw.extend(line.strip() for line in out.splitlines() if line.strip())
        if shutil.which("py"):
            rc, out, _ = run_cmd(["py", "-0p"], timeout=3.0)
            if rc == 0:
                for line in out.splitlines():
                    # Format: " -V:3.12 *        C:\Path\To\python.exe"
                    m = re.search(r"([A-Za-z]:\\[^\r\n]+python[^\r\n]*\.exe)", line, re.IGNORECASE)
                    if m:
                        raw.append(m.group(1).strip())
    else:
        rc, out, _ = run_cmd(["bash", "-lc", "which -a python3 python 2>/dev/null"], timeout=3.0)
        if rc == 0:
            raw.extend(line.strip() for line in out.splitlines() if line.strip())

    # 2. conda / mamba / micromamba environments
    for mgr in ("conda", "mamba", "micromamba"):
        mgr_bin = shutil.which(mgr)
        if not mgr_bin:
            continue
        rc, out, _ = run_cmd([mgr_bin, "env", "list", "--json"], timeout=5.0)
        if rc == 0:
            try:
                data = json.loads(out)
                for env_dir in data.get("envs", []):
                    p = Path(env_dir)
                    raw.append(str(p / ("python.exe" if IS_WINDOWS else "bin/python")))
            except Exception:
                pass

    # 3. Active env variables
    for var in ("CONDA_PREFIX", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        val = os.environ.get(var)
        if not val:
            continue
        p = Path(val)
        if IS_WINDOWS:
            for rel in ("python.exe", "Scripts/python.exe"):
                if (p / rel).is_file():
                    raw.append(str(p / rel))
        else:
            raw.append(str(p / "bin/python"))

    # 4. Common server / desktop virtualenv & installation locations
    home = str(Path.home())
    if IS_WINDOWS:
        local_app = os.environ.get("LOCALAPPDATA", os.path.join(home, "AppData", "Local"))
        prog_data = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
        patterns = [
            f"{home}/miniconda*/python.exe",
            f"{home}/miniconda*/envs/*/python.exe",
            f"{home}/anaconda*/python.exe",
            f"{home}/anaconda*/envs/*/python.exe",
            f"{home}/miniforge*/python.exe",
            f"{home}/miniforge*/envs/*/python.exe",
            f"{home}/mambaforge*/python.exe",
            f"{home}/mambaforge*/envs/*/python.exe",
            f"{home}/.conda/envs/*/python.exe",
            f"{local_app}/Programs/Python/Python*/python.exe",
            f"{local_app}/miniconda*/python.exe",
            f"{local_app}/miniconda*/envs/*/python.exe",
            f"{local_app}/anaconda*/envs/*/python.exe",
            f"{prog_data}/miniconda*/python.exe",
            f"{prog_data}/miniconda*/envs/*/python.exe",
            f"{prog_data}/anaconda*/python.exe",
            f"{prog_data}/anaconda*/envs/*/python.exe",
            "C:/Python*/python.exe",
            "D:/miniconda*/envs/*/python.exe",
            "D:/anaconda*/envs/*/python.exe",
            f"{home}/.venv/Scripts/python.exe",
            f"{home}/*venv*/Scripts/python.exe",
            ".venv/Scripts/python.exe",
            "venv/Scripts/python.exe",
        ]
    else:
        patterns = [
            "/opt/*/bin/python*",
            "/opt/*/*/bin/python*",
            "/opt/*/envs/*/bin/python*",
            "/data/*/bin/python*",
            "/data/*/*/bin/python*",
            "/data/*/*/envs/*/bin/python*",
            "/usr/local/*/bin/python*",
            f"{home}/miniconda*/bin/python*",
            f"{home}/miniconda*/envs/*/bin/python*",
            f"{home}/anaconda*/bin/python*",
            f"{home}/anaconda*/envs/*/bin/python*",
            f"{home}/mambaforge*/envs/*/bin/python*",
            f"{home}/miniforge*/envs/*/bin/python*",
            f"{home}/.conda/envs/*/bin/python*",
            f"{home}/.virtualenvs/*/bin/python*",
            f"{home}/*venv*/bin/python*",
            f"{home}/.venv/bin/python*",
            ".venv/bin/python*",
            "venv/bin/python*",
        ]

    py_name_re = re.compile(r"^python(3(\.\d+)?)?(\.exe)?$", re.IGNORECASE)
    for pat in patterns:
        for hit in glob.glob(pat):
            if py_name_re.match(os.path.basename(hit)):
                raw.append(hit)

    # Sort so canonical `python` / `python3` win over `python3.12` when deduplicating a venv
    def _name_prio(path_str: str) -> tuple[int, str]:
        bn = os.path.basename(path_str).lower()
        if bn in ("python", "python.exe"):
            return (0, path_str)
        if bn in ("python3", "python3.exe"):
            return (1, path_str)
        return (2, path_str)

    raw_sorted = sorted(raw, key=_name_prio)

    seen_keys: set[tuple[str, str]] = set()
    seen_venvs: set[str] = set()
    candidates: list[str] = []
    for path in raw_sorted:
        if not path or _is_windows_store_stub(path) or not os.path.isfile(path):
            continue
        if not IS_WINDOWS and not os.access(path, os.X_OK):
            continue
        p = Path(path)
        # In Windows conda, python.exe lives directly in env root; in venv/POSIX, in Scripts/ or bin/
        parent_name = p.parent.name.lower()
        prefix = p.parent.parent if parent_name in ("bin", "scripts") else p.parent
        prefix_norm = os.path.normcase(str(prefix.resolve()))
        real_norm = os.path.normcase(os.path.realpath(path))

        # Collapse python / python3 / python3.12 inside the same virtualenv/conda env into 1 probe!
        if _is_venv_or_conda_prefix(prefix):
            if prefix_norm in seen_venvs:
                continue
            seen_venvs.add(prefix_norm)
        else:
            key = (prefix_norm, real_norm)
            if key in seen_keys:
                continue
            seen_keys.add(key)

        candidates.append(str(p))
    return candidates


def probe_one_python(py_path: str, probe_gpu_id: int | None) -> dict[str, Any] | None:
    env = os.environ.copy()
    if probe_gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(probe_gpu_id)
    elif env.get("CUDA_VISIBLE_DEVICES") == "":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    rc, out, _ = run_cmd([py_path, "-c", PROBE_SNIPPET], timeout=8.0, env=env)
    if rc != 0 or not out.strip():
        return None
    try:
        data = json.loads(out.strip().splitlines()[-1])
        data["path"] = py_path
        return data
    except Exception:
        return None


def discover_ref_engine_binaries(py_envs: list[dict[str, Any]]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {
        "llama.cpp": [],
        "vllm": [],
        "sglang": [],
    }
    home = str(Path.home())
    ext = ".exe" if IS_WINDOWS else ""
    bin_names = {
        "llama.cpp": [f"llama-server{ext}", f"llama-cli{ext}", f"llama-bench{ext}"],
        "vllm": [f"vllm{ext}"],
        "sglang": [f"sglang{ext}"],
    }

    search_dirs: list[str] = []
    if IS_WINDOWS:
        local_app = os.environ.get("LOCALAPPDATA", os.path.join(home, "AppData", "Local"))
        search_dirs.extend(
            [
                f"{home}/llama.cpp/build/bin/Release",
                f"{home}/llama.cpp/build/bin",
                "C:/llama.cpp/build/bin/Release",
                "C:/llama.cpp/build/bin",
                f"{local_app}/llama.cpp",
            ]
        )
        for pat in (f"{home}/*/Scripts", f"{home}/*/*/Scripts", f"{local_app}/Programs/*"):
            search_dirs.extend(glob.glob(pat))
    else:
        search_dirs.extend(
            [
                "/usr/local/bin",
                "/usr/bin",
                f"{home}/.local/bin",
                "/opt/llama.cpp/build/bin",
                f"{home}/llama.cpp/build/bin",
            ]
        )
        for pat in ("/opt/*/bin", "/opt/*/*/bin", "/data/*/*/bin", "/data/*/llama.cpp/build/bin"):
            search_dirs.extend(glob.glob(pat))

    for engine, names in bin_names.items():
        hits: set[str] = set()
        for nm in names:
            w = shutil.which(nm)
            if w:
                hits.add(w)
            for d in search_dirs:
                cand = os.path.join(d, nm)
                if os.path.isfile(cand) and (IS_WINDOWS or os.access(cand, os.X_OK)):
                    hits.add(cand)
        found[engine] = sorted(hits)

    for e in py_envs:
        pkgs = e.get("packages", {})
        if "vllm" in pkgs:
            tag = f"{e['path']} (vllm=={pkgs['vllm']})"
            if tag not in found["vllm"]:
                found["vllm"].append(tag)
        if "sglang" in pkgs:
            tag = f"{e['path']} (sglang=={pkgs['sglang']})"
            if tag not in found["sglang"]:
                found["sglang"].append(tag)
    return found


def estimate_model_bf16_gib(model_dir: str) -> dict[str, Any]:
    p = Path(model_dir)
    res: dict[str, Any] = {
        "model_dir": str(p),
        "num_params": 0,
        "disk_weight_gib": 0.0,
        "bf16_weight_gib": 0.0,
        "source": None,
    }
    if not p.exists():
        res["error"] = "model_dir does not exist"
        return res

    st_files = sorted(p.glob("*.safetensors"))
    if st_files:
        total_params = 0
        total_disk_bytes = 0
        dtype_bytes = {
            "F64": 8, "I64": 8, "U64": 8,
            "F32": 4, "I32": 4, "U32": 4,
            "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
            "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1,
        }
        for sf in st_files:
            try:
                with open(sf, "rb") as f:
                    hdr_len = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hdr_len).decode("utf-8"))
                for k, meta in hdr.items():
                    if k == "__metadata__" or not isinstance(meta, dict):
                        continue
                    shape = meta.get("shape", [])
                    n = 1
                    for dim in shape:
                        n *= int(dim)
                    dt = meta.get("dtype", "BF16")
                    total_params += n
                    offs = meta.get("data_offsets")
                    if offs and len(offs) == 2:
                        total_disk_bytes += int(offs[1]) - int(offs[0])
                    else:
                        total_disk_bytes += n * dtype_bytes.get(dt, 2)
            except Exception:
                continue
        if total_params > 0:
            res["num_params"] = total_params
            res["disk_weight_gib"] = round(total_disk_bytes / (1024**3), 2)
            res["bf16_weight_gib"] = round((total_params * 2) / (1024**3), 2)
            res["source"] = f"safetensors_headers ({len(st_files)} files)"
            return res

    idx_file = p / "model.safetensors.index.json"
    if idx_file.exists():
        try:
            idx = json.loads(idx_file.read_text(encoding="utf-8"))
            tot_b = int(idx.get("metadata", {}).get("total_size", 0))
            if tot_b > 0:
                res["disk_weight_gib"] = round(tot_b / (1024**3), 2)
                res["bf16_weight_gib"] = res["disk_weight_gib"]
                res["source"] = "model.safetensors.index.json"
                return res
        except Exception:
            pass
    return res


def recommend_cuda_wheel(cuda_ver: str | None) -> str:
    if not cuda_ver:
        return "cu126"
    try:
        parts = [int(x) for x in cuda_ver.split(".")[:2]]
        maj, minor = parts[0], parts[1] if len(parts) > 1 else 0
    except Exception:
        return "cu126"
    if maj >= 13:
        return "cu130"
    if (maj, minor) >= (12, 8):
        return "cu128"
    if (maj, minor) >= (12, 6):
        return "cu126"
    if (maj, minor) >= (12, 4):
        return "cu124"
    if (maj, minor) >= (12, 1):
        return "cu121"
    return "cu118"


def rank_python_env(e: dict[str, Any]) -> tuple[int, int, int, int, int]:
    pkgs = e.get("packages", {})
    return (
        1 if e.get("cuda_available") else 0,
        1 if "transformers" in pkgs else 0,
        1 if "safetensors" in pkgs else 0,
        1 if "accelerate" in pkgs else 0,
        1 if ("flashinfer" in pkgs or "vllm" in pkgs or "sglang" in pkgs) else 0,
    )


def build_recommendation(
    gpu_info: dict[str, Any],
    py_envs: list[dict[str, Any]],
    ref_engines: dict[str, list[str]],
    model_info: dict[str, Any] | None,
) -> dict[str, Any]:
    gpu_envs = [e for e in py_envs if e.get("cuda_available")]
    cpu_torch_envs = [e for e in py_envs if e.get("torch") and not e.get("cuda_available")]
    best_py = gpu_envs[0] if gpu_envs else None

    cu_tag = recommend_cuda_wheel(gpu_info.get("cuda_version"))
    cn_torch_urls = [
        f"https://mirrors.aliyun.com/pytorch-wheels/{cu_tag}",
        f"https://mirror.nju.edu.cn/pytorch/whl/{cu_tag}",
        f"https://mirror.sjtu.edu.cn/pytorch-wheels/{cu_tag}",
    ]
    cn_pypi = "https://pypi.tuna.tsinghua.edu.cn/simple"
    if IS_WINDOWS:
        install_cmd_cn = (
            f"python -m venv .venv_gpu; "
            f".\\.venv_gpu\\Scripts\\pip.exe install --upgrade pip -i {cn_pypi}; "
            f".\\.venv_gpu\\Scripts\\pip.exe install torch --index-url {cn_torch_urls[0]} --extra-index-url {cn_pypi}; "
            f".\\.venv_gpu\\Scripts\\pip.exe install transformers safetensors accelerate -i {cn_pypi}"
        )
        install_cmd_official = (
            f"python -m venv .venv_gpu; .\\.venv_gpu\\Scripts\\pip.exe install --upgrade pip; "
            f".\\.venv_gpu\\Scripts\\pip.exe install torch --index-url https://download.pytorch.org/whl/{cu_tag}; "
            f".\\.venv_gpu\\Scripts\\pip.exe install transformers safetensors accelerate"
        )
    else:
        install_cmd_cn = (
            f"python3 -m venv .venv_gpu && "
            f".venv_gpu/bin/pip install --upgrade pip -i {cn_pypi} && "
            f".venv_gpu/bin/pip install torch --index-url {cn_torch_urls[0]} --extra-index-url {cn_pypi} && "
            f".venv_gpu/bin/pip install transformers safetensors accelerate -i {cn_pypi}"
        )
        install_cmd_official = (
            f"python3 -m venv .venv_gpu && .venv_gpu/bin/pip install --upgrade pip && "
            f".venv_gpu/bin/pip install torch --index-url https://download.pytorch.org/whl/{cu_tag} && "
            f".venv_gpu/bin/pip install transformers safetensors accelerate"
        )

    rec: dict[str, Any] = {
        "has_gpu_pytorch": best_py is not None,
        "recommended_python": best_py["path"] if best_py else None,
        "recommended_python_missing_pkgs": (
            [p for p in ("transformers", "safetensors", "accelerate") if p not in best_py.get("packages", {})]
            if best_py
            else ["torch(cuda)", "transformers", "safetensors", "accelerate"]
        ),
        "cpu_only_torch_detected": [e["path"] for e in cpu_torch_envs],
        "recommended_cuda_wheel": cu_tag,
        "china_pytorch_mirrors": cn_torch_urls,
        "fallback_install_cmd_cn": None if best_py else install_cmd_cn,
        "fallback_install_cmd_official": None if best_py else install_cmd_official,
        "detected_ref_engines": [k for k, v in ref_engines.items() if v],
        "bf16_strategy": None,
        "bf16_guidance": None,
    }

    if model_info and model_info.get("bf16_weight_gib", 0.0) > 0.0:
        need_gib = model_info["bf16_weight_gib"] + 3.0
        free_gpus = [g for g in gpu_info.get("gpus", []) if g.get("is_free")]
        free_gpus_sorted = sorted(free_gpus, key=lambda g: g["free_mib"], reverse=True)
        max_single_gib = (free_gpus_sorted[0]["free_mib"] / 1024.0) if free_gpus_sorted else 0.0
        total_free_gib = sum(g["free_mib"] for g in free_gpus_sorted) / 1024.0

        env_hint = (
            lambda ids: f"$env:CUDA_VISIBLE_DEVICES='{ids}'" if IS_WINDOWS else f"CUDA_VISIBLE_DEVICES={ids}"
        )

        if max_single_gib >= need_gib:
            gid = free_gpus_sorted[0]["index"]
            rec["bf16_strategy"] = "SINGLE_GPU_BF16"
            rec["bf16_guidance"] = (
                f"BF16 weights ({model_info['bf16_weight_gib']:.2f} GiB + 3 GiB headroom) fit on single free GPU {gid} "
                f"({max_single_gib:.2f} GiB free). Run with {env_hint(str(gid))} using recommended_python in BF16."
            )
        elif total_free_gib >= need_gib and len(free_gpus_sorted) >= 2:
            gids = ",".join(str(g["index"]) for g in free_gpus_sorted)
            rec["bf16_strategy"] = "MULTI_GPU_BF16"
            rec["bf16_guidance"] = (
                f"BF16 weights ({model_info['bf16_weight_gib']:.2f} GiB) exceed single GPU ({max_single_gib:.2f} GiB), "
                f"but fit across free GPUs [{gids}] ({total_free_gib:.2f} GiB total). "
                f"Use {env_hint(gids)} with device_map='auto' and dtype=torch.bfloat16."
            )
        else:
            avail_eng = rec["detected_ref_engines"]
            if avail_eng:
                eng_note = f"Use already-installed reference engine(s) {avail_eng} for throughput/quality baseline."
            elif IS_WINDOWS:
                eng_note = "No llama.cpp / vllm / sglang detected; on Windows prefer llama.cpp (native CUDA build with GPU+CPU layer offload) for baseline."
            else:
                eng_note = "No llama.cpp / vllm / sglang detected; consider llama.cpp (lightest GPU+CPU offload) or vllm/sglang for baseline."
            rec["bf16_strategy"] = "OFFLOAD_GOLDEN_PLUS_REF_ENGINE"
            rec["bf16_guidance"] = (
                f"BF16 weights ({model_info['bf16_weight_gib']:.2f} GiB) exceed total free GPU VRAM ({total_free_gib:.2f} GiB). "
                f"DO NOT run pure CPU PyTorch for long generation! "
                f"(1) Baseline: {eng_note} "
                f"(2) Numerical golden_ref: use transformers+accelerate device_map='auto' with max_memory GPU+CPU layer offload "
                f"(moves 1 BF16 layer onto GPU at a time, 10-50x faster than pure CPU) on 1 short + 1 real prompt (4-8 decode steps)."
            )
    return rec


def print_human_report(report: dict[str, Any]) -> None:
    gpu = report["gpu"]
    print(f"=== 1. GPU & CUDA STATUS ({gpu['platform']}) ===")
    print(f"Driver: {gpu['driver_version']} | CUDA: {gpu['cuda_version']} | Free GPUs: {gpu['free_gpu_ids']}")
    for g in gpu["gpus"]:
        tag = "FREE" if g["is_free"] else "BUSY (DO NOT TOUCH)"
        print(
            f"  GPU {g['index']}: {g['name']} | {g['used_mib']}/{g['total_mib']} MiB "
            f"(free {g['free_mib']} MiB, util {g['util_pct']}%) [{tag}]"
        )

    print("\n=== 2. PYTHON & PYTORCH ENVIRONMENTS ===")
    for e in report["python_envs"]:
        if e.get("cuda_available"):
            status = f"GPU-OK (torch {e['torch']}, cuda {e['torch_cuda']}, devs={e['cuda_device_count']})"
        elif e.get("torch"):
            status = f"CPU-ONLY (torch {e['torch']}, cuda={e['torch_cuda']}) [AVOID!]"
        else:
            status = "NO-TORCH"
        pkgs = ", ".join(f"{k}={v}" for k, v in sorted(e.get("packages", {}).items())) or "-"
        print(f"  {e['path']} | py{e['python_version']} | {status} | pkgs: {pkgs}")

    print("\n=== 3. DETECTED REFERENCE ENGINES (vllm / sglang / llama.cpp) ===")
    for eng, hits in report["ref_engines"].items():
        print(f"  {eng:10s}: {', '.join(hits) if hits else '(not found)'}")

    if report.get("model"):
        m = report["model"]
        print("\n=== 4. MODEL BF16 FOOTPRINT ===")
        if "error" in m:
            print(f"  ERROR: {m['error']}")
        else:
            print(
                f"  Dir: {m['model_dir']} | params={m['num_params']/1e9:.2f}B | "
                f"disk={m['disk_weight_gib']:.2f} GiB | BF16={m['bf16_weight_gib']:.2f} GiB ({m['source']})"
            )

    rec = report["recommendation"]
    print("\n=== 5. ACTIONABLE RECOMMENDATION ===")
    if rec["has_gpu_pytorch"]:
        print(f"  [OK] Use GPU Python : {rec['recommended_python']}")
        if rec["recommended_python_missing_pkgs"]:
            print(f"  [NOTE] Missing optional pkgs in that env: {rec['recommended_python_missing_pkgs']}")
    else:
        print(f"  [WARN] No GPU PyTorch found! Install in isolated venv (CUDA wheel={rec['recommended_cuda_wheel']}):")
        print("  [China Mirrors (FAST - Aliyun / NJU / SJTU + TUNA PyPI)]:")
        print(f"    {rec['fallback_install_cmd_cn']}")
        print(f"    Backup PyTorch wheel mirrors: {rec['china_pytorch_mirrors'][1]} | {rec['china_pytorch_mirrors'][2]}")
        print("  [Official PyTorch Index (Overseas)]:")
        print(f"    {rec['fallback_install_cmd_official']}")
    if rec["bf16_strategy"]:
        print(f"  [BF16 Strategy: {rec['bf16_strategy']}]")
        print(f"    {rec['bf16_guidance']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Discover GPU PyTorch, free GPUs, and ref engines (vllm/sglang/llama.cpp).")
    ap.add_argument("--model-dir", default=None, help="Optional HF model directory to estimate BF16 VRAM fit.")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON only.")
    args = ap.parse_args()

    gpu_info = probe_gpus()
    probe_gid = gpu_info["free_gpu_ids"][0] if gpu_info["free_gpu_ids"] else (
        gpu_info["gpus"][0]["index"] if gpu_info["gpus"] else None
    )

    candidates = discover_python_candidates()
    py_envs: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(candidates)))) as ex:
        futs = [ex.submit(probe_one_python, c, probe_gid) for c in candidates]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None:
                py_envs.append(res)
    py_envs.sort(key=rank_python_env, reverse=True)

    ref_engines = discover_ref_engine_binaries(py_envs)
    model_info = estimate_model_bf16_gib(args.model_dir) if args.model_dir else None
    recommendation = build_recommendation(gpu_info, py_envs, ref_engines, model_info)

    report = {
        "gpu": gpu_info,
        "python_envs": py_envs,
        "ref_engines": ref_engines,
        "model": model_info,
        "recommendation": recommendation,
    }
    try:
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print_human_report(report)
    except BrokenPipeError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
