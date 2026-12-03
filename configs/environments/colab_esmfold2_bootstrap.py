"""Standalone pinned Biohub ESMFold2 installer for ephemeral Colab runtimes (domain recipe)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

ENV_DIR = Path("/content/compute-hub/envs/protein.esmfold2.v1/venv")
WEIGHTS_DIR = Path("/content/compute-hub/weights/esmfold2")
HERE = Path(__file__).resolve().parent


def _fetch_artifact(entry: dict) -> None:
    dst = WEIGHTS_DIR / entry["path"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    expected_bytes = int(entry["size_bytes"])
    if dst.is_file() and dst.stat().st_size == expected_bytes:
        return
    tmp = dst.with_name(dst.name + ".part")
    req = urllib.request.Request(entry["url"], headers={"User-Agent": "protein-design-bootstrap/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        while True:
            buf = resp.read(8 * 1024 * 1024)
            if not buf:
                break
            out.write(buf)
    if tmp.stat().st_size != expected_bytes:
        raise RuntimeError(f"Size mismatch for {entry['path']}: got {tmp.stat().st_size}, expected {expected_bytes}")
    tmp.replace(dst)


def main() -> None:
    py312 = shutil.which("python3.12") or shutil.which("python3")
    uv = shutil.which("uv")
    env_py = ENV_DIR / "bin/python"
    if not env_py.is_file():
        ENV_DIR.parent.mkdir(parents=True, exist_ok=True)
        if uv:
            subprocess.run([uv, "venv", "--python", str(py312), str(ENV_DIR)], check=True)
        else:
            subprocess.run([str(py312), "-m", "venv", str(ENV_DIR)], check=True)

    pip_cmd = [uv, "pip", "install", "--python", str(env_py)] if uv else [str(env_py), "-m", "pip", "install"]
    subprocess.run(pip_cmd + ["torch==2.6.0", "--index-url", "https://download.pytorch.org/whl/cu124"], check=True)

    pip_lock = json.loads((HERE / "esmfold2_pip_artifacts.json").read_text(encoding="utf-8"))
    skip = {"torch", "torchvision", "torchaudio", "triton", "esm", "transformers"}
    urls = [
        a["url"]
        for a in pip_lock["artifacts"]
        if a.get("kind") == "wheel"
        and a.get("package", "").lower() not in skip
        and not a.get("package", "").lower().startswith("nvidia-")
    ]
    req_txt = HERE / "locked_wheels.txt"
    req_txt.write_text("\n".join(urls) + "\n", encoding="utf-8")
    subprocess.run(pip_cmd + ["--no-deps", "-r", str(req_txt)], check=True)
    subprocess.run(
        pip_cmd
        + [
            "--no-deps",
            "git+https://github.com/Biohub/esm.git@26b0bc2b771e3e419ea74f445a5f35cc094a1509",
            "git+https://github.com/huggingface/transformers.git@ef32577f55da19a4989cd7b22e004dc43a4998cb",
        ],
        check=True,
    )

    manifest = json.loads((HERE / "esmfold2_artifacts.json").read_text(encoding="utf-8"))
    entries = [
        a
        for a in manifest["artifacts"]
        if a["path"].startswith("biohub--ESMC-6B/") or a["path"].startswith("biohub--ESMFold2/")
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_fetch_artifact, e) for e in entries]
        for fut in as_completed(futs):
            fut.result()

    print("ESMFOLD2_COLAB_BOOTSTRAP_OK")


if __name__ == "__main__":
    main()
