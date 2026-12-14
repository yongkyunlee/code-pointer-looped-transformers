"""Pinned llama.cpp runtime for the private Kaggle T4×2 notebook."""

import contextlib
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL_REPO = "ggml-org/TML-d24-varloop-research-GGUF"
MODEL_ALIAS = MODEL_REPO + ":IQ4_NL"
MODEL_REV = "7af7f5e17b57395455bd8a37d8cfefa98824ca6e"
MODEL_FILE = "TML-d24-varloop-research-IQ4_NL.gguf"
MODEL_SHA256 = "e9f70a167e54794bebce2d456b2118730b74fa7c35e23cb1abd4378f66b17bb2"
MODEL_BYTES = 17627940800
LLAMA_REV = "8a97fa98ab1a454709bbf5ac979661feaeadec40"
LLAMA_TAG = "b12628"
RELEASE_FILE = f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
RELEASE_SHA256 = "3f49b2b7a86b545ec2014a6e504f25de5d363494d28c4b07f1a0cba9b4a278f5"
CUDART_FILE = "cudart-" + RELEASE_FILE
CUDART_SHA256 = "abbeda7b95155a65c585ae1f5c4c35e84daffff3d6c44d740adb647d9bed4297"
SOURCE_SHA256 = "9fe50dd4e04ce5f8d0776735c6c548a21bf12478b834317ec7e479856031d2b2"


def request_payload(prompt, max_tokens=768):
    return {
        "model": MODEL_ALIAS,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "top_k": 1, "samplers": ["top_k", "temperature"],
        "repeat_penalty": 1.0, "seed": 0, "max_tokens": max_tokens,
        "reasoning_effort": "none", "reasoning_budget_tokens": 512, "cache_prompt": False, "stream": False,
    }


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url, path, expected):
    if not path.is_file() or _sha256(path) != expected:
        partial = path.with_suffix(".partial")
        subprocess.run(["curl", "-fLsS", "--retry", "4", "--retry-all-errors",
                        "--connect-timeout", "25", url, "-o", str(partial)], check=True)
        if _sha256(partial) != expected:
            raise ValueError(f"Wrong SHA-256 for {path.name}")
        partial.replace(path)


def _driver_library():
    candidates = []
    try:
        listing = subprocess.check_output(["ldconfig", "-p"], text=True)
        candidates.extend(re.findall(r"^\s*libcuda\.so\.1\s+.*? => (\S+)", listing, re.M))
    except (OSError, subprocess.CalledProcessError):
        pass
    for directory in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if directory:
            candidates.append(str(Path(directory) / "libcuda.so.1"))
    for pattern in ("/usr/lib64-nvidia/libcuda.so.1", "/usr/local/nvidia/lib*/libcuda.so.1",
                    "/usr/lib/x86_64-linux-gnu*/libcuda.so.1", "/usr/lib*/libcuda.so.1",
                    "/usr/local/cuda*/compat/libcuda.so.1"):
        candidates.extend(glob.glob(pattern))
    for path in map(Path, candidates):
        if "stubs" not in path.parts and path.is_file():
            return path
    raise RuntimeError("Could not locate the installed T4 driver library libcuda.so.1")


def _environment(binary, driver):
    paths = [str(binary.parent), str(Path(driver).parent), os.environ.get("LD_LIBRARY_PATH", "")]
    return {
        **os.environ, "CUDA_VISIBLE_DEVICES": "0,1",
        "LD_LIBRARY_PATH": ":".join(path for path in paths if path),
    }


def _devices(binary, driver):
    env = _environment(binary, driver)
    result = subprocess.run([str(binary), "--verbosity", "4", "--list-devices"], env=env,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode or not all(
        re.search(rf"CUDA{gpu}:[^\n]*\bT4\b", result.stdout) for gpu in (0, 1)
    ):
        backend = binary.parent / "libggml-cuda.so"
        libraries = subprocess.run(["ldd", str(backend)], env=env, text=True, capture_output=True)
        raise RuntimeError(f"CUDA device detection failed: {result.stdout[-2400:]}\n{libraries.stdout}{libraries.stderr}")
    return result.stdout


def _binary(cache, driver):
    archive = cache / RELEASE_FILE
    release_bin = cache / ("llama-" + LLAMA_TAG) / "llama-server"
    try:
        if not release_bin.is_file():
            _download(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{RELEASE_FILE}",
                      archive, RELEASE_SHA256)
            subprocess.run(["tar", "-xf", str(archive), "-C", str(cache)], check=True)
        # ggml-cuda is loaded dynamically. Its $ORIGIN is the directory holding
        # libggml-cuda.so. Kaggle's CUDA 13 libraries cannot satisfy CUDA 12 SONAMEs.
        if not all((release_bin.parent / lib).is_file() for lib in
                   ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")):
            runtime_archive = cache / CUDART_FILE
            _download(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{CUDART_FILE}",
                      runtime_archive, CUDART_SHA256)
            subprocess.run(["tar", "-xf", str(runtime_archive), "--strip-components=1",
                            "-C", str(release_bin.parent)], check=True)
        return release_bin, _devices(release_bin, driver), "official CUDA 12.8 binary and runtime"
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Building identical revision for this Kaggle image: {exc}", flush=True)
    archive = cache / "llama-src.tar.gz"
    _download(f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_REV}", archive, SOURCE_SHA256)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(cache)], check=True)
    source = cache / ("llama.cpp-" + LLAMA_REV)
    build = source / "build"
    subprocess.run(["cmake", "-S", str(source), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                    "-DGGML_CUDA=ON", "-DGGML_CUDA_NCCL=OFF", "-DCMAKE_CUDA_ARCHITECTURES=75-real",
                    "-DGGML_CUDA_CCCL_VERSION=v3.4.3",
                    f"-DCUDA_cuda_driver_LIBRARY:FILEPATH={driver}", "-DLLAMA_BUILD_APP=OFF",
                    "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_UI=OFF",
                    "-DLLAMA_OPENSSL=OFF"], check=True)
    subprocess.run(["cmake", "--build", str(build), "--target", "llama-server", "-j",
                    str(min(4, os.cpu_count() or 1))], check=True)
    binary = build / "bin" / "llama-server"
    return binary, _devices(binary, driver), "source build for SM75"


def prepare_runtime(cache_dir):
    """Stage large files outside /kaggle/working and return a JSON-safe manifest."""
    cache = Path(cache_dir).resolve()
    cache.mkdir(exist_ok=True, parents=True)
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    if len(inventory) != 2 or not all(re.search(r"\bT4\b", row) for row in inventory):
        raise RuntimeError(f"Expected Kaggle T4×2, found {inventory}")
    print(f"Preparing {LLAMA_TAG} for {inventory}", flush=True)
    driver = _driver_library()
    print(f"Using installed CUDA driver {driver}", flush=True)
    binary, devices, build_type = _binary(cache, driver)
    print(f"Downloading and verifying {MODEL_FILE} ({MODEL_BYTES:,} bytes)", flush=True)
    try:
        from huggingface_hub import hf_hub_download
        model = Path(hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REV,
                                     cache_dir=cache / "hub", token=False))
        if model.stat().st_size != MODEL_BYTES or _sha256(model) != MODEL_SHA256:
            raise ValueError("Downloaded model failed size or SHA-256 check")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Retrying pinned model through its resolve URL: {type(exc).__name__}", flush=True)
        model = cache / MODEL_FILE
        _download(f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{MODEL_FILE}", model, MODEL_SHA256)
    return {"model": str(model), "binary": str(binary), "model_alias": MODEL_ALIAS,
            "model_revision": MODEL_REV, "model_sha256": MODEL_SHA256, "model_bytes": MODEL_BYTES,
            "llama_revision": LLAMA_REV, "llama_tag": LLAMA_TAG, "llama_build": build_type,
            "nvidia_smi": inventory, "devices": devices, "driver_library": str(driver),
            "release_runtime_sha256": CUDART_SHA256 if build_type.startswith("official") else None}


def _api(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"{url}: HTTP {exc.code}: {detail[:2000]}") from exc


def reply(url, prompt, max_tokens=768):
    """Return the full server response, including choices, stop reason and usage."""
    return _api(url + "/v1/chat/completions", request_payload(prompt, max_tokens))


def verify_log(log, depth):
    expected_layers = 24 + 12 * (depth - 1)
    if not re.search(r"Using metadata override[^\n]*'inkling2_loop\.loop\.count'\s*=\s*" +
                     str(depth) + r"\b", log):
        raise RuntimeError("llama.cpp did not acknowledge the requested loop override")
    if not re.search(r"\bn_layer\s*=\s*" + str(expected_layers) + r"\b", log):
        raise RuntimeError(f"llama.cpp did not report {expected_layers} effective layers")
    sizes = {key: float(value) for key, value in re.findall(
        r"\b(CUDA[01])\s+model buffer size\s*=\s*([\d.]+) MiB", log)}
    if any(sizes.get(f"CUDA{i}", 0) < 1024 for i in (0, 1)):
        raise RuntimeError(f"Expected model weights on both GPUs, got {sizes}")
    return {"depth": depth, "effective_layers": expected_layers, "model_buffers_mib": sizes}


@contextlib.contextmanager
def server(runtime, depth, log_dir):
    if depth not in range(1, 6):
        raise ValueError("Expected depths 1 to 5")
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    index = len(list(log_dir.glob(f"depth-{depth}-*.log"))) + 1
    path = log_dir / f"depth-{depth}-{index}.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    # llama.cpp assigns GPUs over all virtual layer slots plus the output slot.
    # Fix the physical cut after block 14 at every depth, away from rounding ties.
    slots_plus_output = 25 + 12 * (depth - 1)
    split = f"14.5,{slots_plus_output - 14.5}"
    command = [runtime["binary"], "--model", runtime["model"], "--alias", MODEL_ALIAS,
               "--host", "127.0.0.1", "--port", str(port), "--device", "CUDA0,CUDA1",
               "--split-mode", "layer", "--tensor-split", split, "--n-gpu-layers", "999",
               "--fit", "off", "--ctx-size", "2048", "--parallel", "1", "--batch-size", "128",
               "--ubatch-size", "128", "--jinja", "--reasoning-effort", "none", "--no-mmproj",
               "--verbosity", "4", "--no-log-prefix",
               "--override-kv", f"inkling2_loop.loop.count=int:{depth}"]
    with path.open("wb") as output:
        process = subprocess.Popen(command, env=_environment(Path(runtime["binary"]), runtime["driver_library"]),
                                   stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 480
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    if _api(url + "/health", timeout=3).get("status") == "ok":
                        break
                except (URLError, TimeoutError, RuntimeError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"Server launch failed at depth {depth}:\n{path.read_text(errors='replace')[-3200:]}")
            evidence = verify_log(path.read_text(errors="replace"), depth)
            probe = _api(url + "/apply-template", request_payload("Verify prompt serialization."))
            if "Thinking effort level: 0<|end_message|>" not in probe["prompt"]:
                raise RuntimeError(f"Template did not render zero thinking effort: {probe}")
            evidence.update(command=command, reasoning_probe=probe["prompt"])
            path.with_suffix(".json").write_text(json.dumps(evidence, indent=2) + "\n")
            print(f"Depth {depth}: {evidence['effective_layers']} layers, {evidence['model_buffers_mib']} MiB", flush=True)
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
