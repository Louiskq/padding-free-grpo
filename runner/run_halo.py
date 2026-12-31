"""Run one shell command on Modal from an exact commit of my own Halo checkout.

    caffeinate -i modal run --detach runner/run_halo.py --name smoke --gpu none --commit <sha> \
        --cmd 'python scripts/benchmarks/reference/compare.py show qwen3-4b-offline-grpo-1gpu'

The image supplies Python, CUDA and the packages. Halo itself comes from a git bundle of my local clone, never from
the image's /workspace: the job stops before the command if `import halo` resolves anywhere else. Commands write
their results to $OUT, which is saved to the Volume (even when the command fails) and downloaded to results/<name>/.
--script sends one file of mine along, which the command finds at $OUT/script.py.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

# Keeps Modal's own Python packages apart from the image's, so the image's packages stay as published.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
VOLUME = "halo-padding-free"
CODE = "/root/halo-src"
OUT = "/root/out"
VOL = "/vol"
MAX_SAVED_BYTES = 2 * 1024**3
MAX_DOWNLOADED_BYTES = 50 * 1024**2
# Minutes the command may run. Modal's own limit sits above it, so results are still saved after a timeout.
TIMEOUT_MIN = int(os.environ.get("RUN_TIMEOUT_MIN", "20"))
SAVE_GRACE_MIN = 10

app = modal.App("halo-padding-free")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": CODE,
            "HF_HOME": f"{VOL}/hf",
            "HF_DATASETS_CACHE": "/root/scratch/datasets",
            "HALO_DATA_ROOT": "/root/scratch",
            "REF_ROOT": "/root/scratch/reference",
            "HALO_IN_CONTAINER": "1",
        }
    )
)
COMMON = {
    "image": image,
    "volumes": {VOL: volume},
    "timeout": (TIMEOUT_MIN + SAVE_GRACE_MIN) * 60,
    "retries": 0,
    "max_containers": 1,
    "single_use_containers": True,
    "scaledown_window": 2,
}


def _sh(command: list[str], **kwargs) -> str:
    return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE, **kwargs).stdout.strip()


def _checkout(commit: str, bundle: str) -> None:
    """My code at `commit`, cloned from the bundle, and proof that Python imports it."""
    _sh(["git", "init", "--quiet", CODE])
    # Not `git clone`, which takes only branches from a bundle: this one holds a single ref outside refs/heads.
    _sh(["git", "fetch", "--quiet", f"{VOL}/{bundle}", "+refs/runner/*:refs/runner/*"], cwd=CODE)
    _sh(["git", "checkout", "--quiet", "--detach", commit], cwd=CODE)
    head = _sh(["git", "rev-parse", "HEAD"], cwd=CODE)
    imported = _sh([sys.executable, "-c", "import halo; print(halo.__file__ or list(halo.__path__)[0])"], cwd=CODE)
    print(f"[runner] commit   {head}")
    print(f"[runner] halo     {imported}")
    if head != commit or not imported.startswith(f"{CODE}/"):
        raise RuntimeError(f"wrong code: wanted {commit} from {CODE}, got {head} from {imported}")


def _run(command: str, log: Path, timeout_s: int) -> int:
    """Streams the command's output to this log and to `log`. Exit code 124 means it was stopped at the timeout."""
    env = os.environ | {"OUT": OUT}
    with log.open("w") as sink:
        process = subprocess.Popen(
            ["bash", "-c", command], cwd=CODE, env=env, text=True, start_new_session=True, stdout=sink, stderr=sink
        )
        tail = subprocess.Popen(["tail", "-n", "+1", "-F", str(log)], stderr=subprocess.DEVNULL)
        try:
            return process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            # SIGINT first: compare.py then stops the launch it started.
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=130)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            return 124
        finally:
            time.sleep(1)
            tail.terminate()


def _save(name: str) -> None:
    """Copies $OUT to the Volume, leaving out caches and anything over MAX_SAVED_BYTES."""
    skipped = []

    def ignore(directory, entries):
        paths = [Path(directory) / entry for entry in entries]
        drop = [p.name for p in paths if p.is_file() and p.stat().st_size > MAX_SAVED_BYTES]
        skipped.extend(f"{directory}/{entry}" for entry in drop)
        # Each launch's model output and dataset cache: many GB, and rebuilt by any rerun.
        return {*drop, *({"output", "datasets-cache", "__pycache__"} & set(entries))}

    shutil.copytree(OUT, f"{VOL}/results/{name}", dirs_exist_ok=True, ignore=ignore)
    volume.commit()
    print(f"[runner] saved to the Volume: results/{name}" + (f", skipped {skipped}" if skipped else ""), flush=True)


def _job(name: str, commit: str, bundle: str, command: str, gpu: str, timeout_s: int, script: str | None) -> dict:
    started = time.time()
    target = Path(VOL, "results", name)
    if target.exists():
        # Modal restarts a preempted job from the start. Stopping here keeps one job from being paid for twice.
        raise RuntimeError(f"results/{name} already exists on the Volume: preempted job, or a reused name")
    target.mkdir(parents=True)
    (target / "STARTED").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    volume.commit()
    for directory in (OUT, "/root/scratch/datasets"):
        Path(directory).mkdir(parents=True, exist_ok=True)
    meta = {"name": name, "commit": commit, "command": command, "gpu": gpu, "image": IMAGE, "exit_code": None}
    try:
        if gpu != "none":
            query = "--query-gpu=name,driver_version,memory.total,memory.used"
            meta["nvidia_smi"] = _sh(["nvidia-smi", query, "--format=csv,noheader"])
            print(f"[runner] gpu      {meta['nvidia_smi']}")
        _checkout(commit, bundle)
        if script is not None:
            # Kept beside the results, and outside the checkout, which has to stay exactly the commit.
            Path(OUT, "script.py").write_text(script)
        print(f"[runner] command  {command}", flush=True)
        meta["exit_code"] = _run(command, Path(OUT, "job.log"), timeout_s)
    except Exception as error:
        meta["runner_error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        meta["container_seconds"] = round(time.time() - started, 1)
        Path(OUT, "job.json").write_text(json.dumps(meta, indent=1))
        _save(name)
    print(f"[runner] exit {meta['exit_code']} after {meta['container_seconds']} s", flush=True)
    return meta


@app.function(cpu=4, memory=16 * 1024, **COMMON)
def cpu_job(**kwargs) -> dict:
    return _job(**kwargs)


@app.function(gpu="H200", cpu=8, memory=64 * 1024, **COMMON)
def gpu_job(**kwargs) -> dict:
    return _job(**kwargs)


def _upload_bundle(repo: Path, commit: str) -> str:
    """The commit and its history as one file on the Volume, uploaded once per commit."""
    remote = f"bundles/{commit}.bundle"
    try:
        if any(entry.path.endswith(f"{commit}.bundle") for entry in volume.iterdir("bundles")):
            return remote
    except modal.exception.NotFoundError:
        pass  # the first upload creates the folder
    # A bundle needs a named ref. This one lives only for the length of the command.
    ref, local = f"refs/runner/{commit}", Path(f"/tmp/halo-{commit}.bundle")
    _sh(["git", "update-ref", ref, commit], cwd=repo)
    try:
        subprocess.run(["git", "bundle", "create", "--quiet", str(local), ref], cwd=repo, check=True)
        with volume.batch_upload() as batch:
            batch.put_file(local, remote)
    finally:
        _sh(["git", "update-ref", "-d", ref], cwd=repo)
        local.unlink(missing_ok=True)
    return remote


def _download(name: str, destination: Path) -> None:
    prefix = f"results/{name}/"
    for entry in volume.iterdir(f"results/{name}", recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        if entry.size > MAX_DOWNLOADED_BYTES:
            print(f"left on the Volume ({entry.size / 1e6:.0f} MB): modal volume get {VOLUME} {entry.path}")
            continue
        path = destination / entry.path.removeprefix(prefix)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as sink:
            volume.read_file_into_fileobj(entry.path, sink)


@app.local_entrypoint()
def main(name: str, commit: str, cmd: str, gpu: str = "none", repo: str = "../halo", script: str = ""):
    here = Path(__file__).resolve().parents[1]
    source = (here / repo).resolve()
    if gpu not in ("none", "h200"):
        raise SystemExit("--gpu is none or h200")
    destination = here / "results" / name
    if destination.exists():
        raise SystemExit(f"{destination} exists: every job gets its own --name")
    text = Path(script).read_text() if script else None
    commit = _sh(["git", "rev-parse", "--verify", f"{commit}^{{commit}}"], cwd=source)
    bundle = _upload_bundle(source, commit)
    function = cpu_job if gpu == "none" else gpu_job
    try:
        meta = function.remote(
            name=name, commit=commit, bundle=bundle, command=cmd, gpu=gpu, timeout_s=TIMEOUT_MIN * 60, script=text
        )
    finally:
        _download(name, destination)
        print(f"results in {destination}")
    raise SystemExit(meta["exit_code"])
