#!/usr/bin/env python3
"""REST API for vllm_arch_map — spawns GPU containers/Jobs on demand.

Backends:
  BACKEND=docker  — docker run per job, GPU released on exit
  BACKEND=k8s     — kubectl/oc Job per job, GPU released on completion
  BACKEND=local   — subprocess on this machine (legacy, holds GPU)
"""

import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

BACKEND = os.getenv("BACKEND", "local")
CONTAINER_IMAGE = os.getenv("CONTAINER_IMAGE", "arch-map-api:latest")
K8S_NAMESPACE = os.getenv("K8S_NAMESPACE", "kernel-smith")
K8S_CLI = os.getenv("K8S_CLI", "oc")
DOCKER_CLI = os.getenv("DOCKER_CLI", "sudo docker")

VLLM_VENV = os.getenv("VLLM_VENV", "/opt/vllm")
PYTHON_BIN = os.getenv("VLLM_PYTHON_BIN", f"{VLLM_VENV}/bin/python")
ARCH_MAP_DIR = Path(os.getenv("ARCH_MAP_DIR", "/opt/vllm_arch_map"))
RUN_SCRIPT = Path(os.getenv("MODEL_ARCH_MAP_SCRIPT", str(ARCH_MAP_DIR / "run_ab_regression.py")))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/work/out"))
AB_CONFIG_PATH = Path(os.getenv("AB_CONFIG", "/opt/arch-map-api/ab_config.json"))
HF_CACHE = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
HOST = os.getenv("API_HOST", "0.0.0.0")
PORT = int(os.getenv("API_PORT", "8080"))

DEFAULT_AB_CONFIG: Dict[str, Any] = {
    "gpu": 0,
    "model": "nvidia/Qwen3-30B-A3B-NVFP4",
    "config_a": "cutlass: --linear-backend cutlass",
    "config_b": "b12x: --linear-backend flashinfer_b12x --moe-backend flashinfer_b12x --enforce-eager",
    "common_flags": "--trust-remote-code --gpu-memory-utilization 0.8",
    "workload": ["prefill:128,1,2"],
    "ncu": True,
}


def load_default_config() -> Dict[str, Any]:
    if AB_CONFIG_PATH.exists():
        try:
            data = json.loads(AB_CONFIG_PATH.read_text(encoding="utf-8"))
            merged = dict(DEFAULT_AB_CONFIG)
            merged.update(data)
            return merged
        except Exception:
            pass
    else:
        try:
            AB_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            AB_CONFIG_PATH.write_text(json.dumps(DEFAULT_AB_CONFIG, indent=2), encoding="utf-8")
        except Exception:
            pass
    return dict(DEFAULT_AB_CONFIG)


def _build_runner_args(params: Dict[str, Any], out_dir: str) -> List[str]:
    args = [
        "--model", str(params["model"]),
        "--config-a", str(params["config_a"]),
        "--config-b", str(params["config_b"]),
        "--common-flags", str(params["common_flags"]),
        "--workload",
    ]
    wl = params.get("workload", ["prefill:128,1,2"])
    if isinstance(wl, str):
        args.append(wl)
    else:
        args.extend(str(w) for w in wl)
    args.extend(["-o", out_dir])
    if params.get("ncu", True):
        args.append("--ncu")
    return args


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class LocalRunner:
    """Legacy: run as subprocess on this machine (holds GPU)."""

    def start(self, job_id: str, params: Dict[str, Any], job_out_dir: Path, log_path: Path) -> None:
        cmd = [PYTHON_BIN, str(RUN_SCRIPT)] + _build_runner_args(params, str(job_out_dir))
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(params.get("gpu", 0))
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(ARCH_MAP_DIR), check=False)
        self._return_code = proc.returncode

    @property
    def return_code(self) -> int:
        return self._return_code

    def get_logs(self, job_id: str, log_path: Path, tail: int) -> str:
        if not log_path.exists():
            return ""
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-tail:])


class DockerRunner:
    """Spawn a docker container per job. GPU released when container exits."""

    def start(self, job_id: str, params: Dict[str, Any], job_out_dir: Path, log_path: Path) -> None:
        gpu = params.get("gpu", 0)
        runner_args = _build_runner_args(params, "/work/out/" + job_id)
        container_name = f"archmap-{job_id}"

        cmd_parts = DOCKER_CLI.split() + [
            "run", "--rm",
            "--name", container_name,
            "--user", "0",
            "--runtime", "nvidia",
            "--gpus", f'"device={gpu}"',
            "--ipc=host",
            "--cap-add=SYS_ADMIN",
            "--entrypoint", "/usr/bin/python3",
            "-v", f"{job_out_dir}:/work/out/{job_id}",
            "-v", f"{HF_CACHE}:/work/.cache/huggingface",
            "-e", "HF_HOME=/work/.cache/huggingface",
            CONTAINER_IMAGE,
            "/opt/vllm_arch_map/vllm_arch_map/run_ab_regression.py",
        ] + runner_args

        with log_path.open("w", encoding="utf-8") as lf:
            lf.write(f"$ {' '.join(cmd_parts)}\n\n")
            lf.flush()
            proc = subprocess.run(cmd_parts, stdout=lf, stderr=subprocess.STDOUT, check=False)
        self._return_code = proc.returncode

    @property
    def return_code(self) -> int:
        return self._return_code

    def get_logs(self, job_id: str, log_path: Path, tail: int) -> str:
        if not log_path.exists():
            return ""
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-tail:])


DCGM_NAMESPACE = os.getenv("DCGM_NAMESPACE", "nvidia-gpu-operator")
DCGM_LABEL = os.getenv("DCGM_LABEL", "app=nvidia-dcgm")


class K8sRunner:
    """Create a K8s/OpenShift Job per profiling run. GPU released on completion."""

    def _dcgm_pods(self) -> List[str]:
        """List all DCGM pod names."""
        try:
            result = subprocess.run(
                [K8S_CLI, "get", "pods", "-n", DCGM_NAMESPACE,
                 "-l", DCGM_LABEL,
                 "-o", "jsonpath={.items[*].metadata.name}"],
                capture_output=True, text=True, check=False, timeout=10,
            )
            return result.stdout.strip().split() if result.stdout.strip() else []
        except Exception:
            return []

    def _dcgm_pause(self, lf) -> List[str]:
        """Pause DCGM profiling on all GPU nodes. Returns pod names for resume."""
        pods = self._dcgm_pods()
        if not pods:
            lf.write("No DCGM pods found — skipping pause\n")
            lf.flush()
            return []
        for pod in pods:
            lf.write(f"Pausing DCGM on {pod}...\n")
            lf.flush()
            try:
                subprocess.run(
                    [K8S_CLI, "exec", pod, "-n", DCGM_NAMESPACE,
                     "-c", "nvidia-dcgm-ctr",
                     "--", "dcgmi", "profile", "--pause"],
                    stdout=lf, stderr=subprocess.STDOUT, check=False, timeout=30,
                )
            except Exception as exc:
                lf.write(f"  pause failed on {pod}: {exc}\n")
                lf.flush()
        return pods

    def _dcgm_resume(self, pods: List[str], lf) -> None:
        """Resume DCGM profiling on all GPU nodes."""
        for pod in pods:
            try:
                lf.write(f"\nResuming DCGM on {pod}...\n")
                lf.flush()
                subprocess.run(
                    [K8S_CLI, "exec", pod, "-n", DCGM_NAMESPACE,
                     "-c", "nvidia-dcgm-ctr",
                     "--", "dcgmi", "profile", "--resume"],
                    stdout=lf, stderr=subprocess.STDOUT, check=False, timeout=30,
                )
            except Exception as exc:
                lf.write(f"  resume failed on {pod}: {exc}\n")
                lf.flush()

    def start(self, job_id: str, params: Dict[str, Any], job_out_dir: Path, log_path: Path) -> None:
        runner_args = _build_runner_args(params, f"/work/out/{job_id}")
        job_manifest = {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": job_id,
                "namespace": K8S_NAMESPACE,
                "labels": {"app": "arch-map-runner", "job-id": job_id},
            },
            "spec": {
                "backoffLimit": 0,
                "template": {
                    "metadata": {"labels": {"app": "arch-map-runner", "job-id": job_id}},
                    "spec": {
                        "restartPolicy": "Never",
                        "serviceAccountName": "arch-map-api",
                        "tolerations": [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}],
                        "imagePullSecrets": [{"name": "kernel-smith-vllm-arch-map-pull-secret"}],
                        "securityContext": {"runAsNonRoot": False, "seccompProfile": {"type": "RuntimeDefault"}},
                        "containers": [{
                            "name": "runner",
                            "image": CONTAINER_IMAGE,
                            "command": ["/usr/bin/python3", "/opt/vllm_arch_map/vllm_arch_map/run_ab_regression.py"] + runner_args,
                            "resources": {
                                "requests": {"cpu": "2", "memory": "16Gi", "nvidia.com/gpu": "1"},
                                "limits": {"cpu": "8", "memory": "64Gi", "nvidia.com/gpu": "1"},
                            },
                            "securityContext": {
                                "runAsUser": 0,
                                "allowPrivilegeEscalation": True,
                                "readOnlyRootFilesystem": False,
                                "capabilities": {"drop": ["ALL"], "add": ["SYS_ADMIN"]},
                            },
                            "volumeMounts": [
                                {"name": "out", "mountPath": "/work/out"},
                                {"name": "dshm", "mountPath": "/dev/shm"},
                            ],
                        }],
                        "volumes": [
                            {"name": "out", "persistentVolumeClaim": {"claimName": "arch-map-out"}},
                            {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "8Gi"}},
                        ],
                    },
                },
            },
        }

        manifest_path = job_out_dir / "job.json"
        manifest_path.write_text(json.dumps(job_manifest, indent=2))

        dcgm_pods: List[str] = []
        with log_path.open("w", encoding="utf-8") as lf:
            if params.get("ncu", False):
                dcgm_pods = self._dcgm_pause(lf)

            lf.write(f"Creating K8s Job {job_id}\n")
            lf.flush()
            proc = subprocess.run(
                [K8S_CLI, "apply", "-f", str(manifest_path)],
                stdout=lf, stderr=subprocess.STDOUT, check=False,
            )
            if proc.returncode != 0:
                if dcgm_pods:
                    self._dcgm_resume(dcgm_pods, lf)
                self._return_code = proc.returncode
                return

            lf.write(f"\nWaiting for pod to start...\n")
            lf.flush()
            for _ in range(120):
                check = subprocess.run(
                    [K8S_CLI, "get", "pods", "-n", K8S_NAMESPACE,
                     "-l", f"job-name={job_id}",
                     "-o", "jsonpath={.items[0].status.phase}"],
                    capture_output=True, text=True, check=False,
                )
                if check.stdout.strip() in ("Running", "Succeeded", "Failed"):
                    break
                time.sleep(5)

            lf.write(f"Streaming logs from Job {job_id}...\n\n")
            lf.flush()
            log_proc = subprocess.Popen(
                [K8S_CLI, "logs", f"job/{job_id}", "-n", K8S_NAMESPACE, "-f"],
                stdout=lf, stderr=subprocess.STDOUT,
            )
            log_proc.wait()

            for _ in range(12):
                status = subprocess.run(
                    [K8S_CLI, "get", f"job/{job_id}", "-n", K8S_NAMESPACE,
                     "-o", "jsonpath={.status.conditions[*].type}"],
                    capture_output=True, text=True, check=False,
                )
                if "Complete" in status.stdout or "Failed" in status.stdout:
                    break
                time.sleep(5)

            if "Complete" in status.stdout:
                self._return_code = 0
                lf.write(f"\nJob {job_id} completed successfully.\n")
            else:
                self._return_code = 1
                lf.write(f"\nJob {job_id} failed.\n")
            lf.flush()

            lf.write(f"Deleting Job {job_id}...\n")
            lf.flush()
            subprocess.run(
                [K8S_CLI, "delete", f"job/{job_id}", "-n", K8S_NAMESPACE],
                stdout=lf, stderr=subprocess.STDOUT, check=False,
            )

            if dcgm_pods:
                self._dcgm_resume(dcgm_pods, lf)

    @property
    def return_code(self) -> int:
        return self._return_code

    def get_logs(self, job_id: str, log_path: Path, tail: int) -> str:
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            local_logs = lines[-tail:]
        else:
            local_logs = []

        try:
            result = subprocess.run(
                [K8S_CLI, "logs", f"job/{job_id}", "-n", K8S_NAMESPACE, "--tail", str(tail)],
                capture_output=True, text=True, check=False, timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout
        except Exception:
            pass

        return "\n".join(local_logs)


VALID_JOB_TYPES = {"ab-regression"}


def _get_runner():
    if BACKEND == "docker":
        return DockerRunner()
    elif BACKEND in ("k8s", "openshift"):
        return K8sRunner()
    else:
        return LocalRunner()


# ---------------------------------------------------------------------------
# Job Manager
# ---------------------------------------------------------------------------

class JobManager:
    def __init__(self) -> None:
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self._state_lock = threading.Lock()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def submit(self, job_type: str, overrides: Dict[str, Any], job_id: Optional[str] = None) -> Dict[str, Any]:
        if job_type not in VALID_JOB_TYPES:
            raise ValueError(f"Unknown job_type: {job_type}. Valid: {', '.join(VALID_JOB_TYPES)}")

        if job_id:
            with self._state_lock:
                if job_id in self.jobs:
                    return self.jobs[job_id]
        else:
            job_id = f"ab-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

        params = load_default_config()
        params.update({k: v for k, v in overrides.items() if v is not None})

        job_out_dir = OUTPUT_DIR / job_id
        job_out_dir.mkdir(parents=True, exist_ok=True)
        log_path = job_out_dir / "runner.log"

        record: Dict[str, Any] = {
            "job_id": job_id,
            "job_type": job_type,
            "status": "queued",
            "backend": BACKEND,
            "params": params,
            "output_dir": str(job_out_dir),
            "log_file": str(log_path),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "started_at": None,
            "finished_at": None,
            "return_code": None,
            "error": None,
        }
        with self._state_lock:
            self.jobs[job_id] = record

        t = threading.Thread(target=self._run_worker, args=(job_id,), daemon=True)
        t.start()
        return record

    def _run_worker(self, job_id: str) -> None:
        with self._state_lock:
            record = self.jobs[job_id]
            record["status"] = "running"
            record["started_at"] = datetime.now(timezone.utc).isoformat()

        runner = _get_runner()
        job_out_dir = Path(record["output_dir"])
        log_path = Path(record["log_file"])

        try:
            runner.start(job_id, record["params"], job_out_dir, log_path)
            with self._state_lock:
                record["return_code"] = runner.return_code
                record["status"] = "succeeded" if runner.return_code == 0 else "failed"
        except Exception as exc:
            with self._state_lock:
                record["error"] = str(exc)
                record["status"] = "failed"
        finally:
            with self._state_lock:
                record["finished_at"] = datetime.now(timezone.utc).isoformat()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._state_lock:
            rec = self.jobs.get(job_id)
            return dict(rec) if rec else None

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._state_lock:
            return [dict(j) for j in self.jobs.values()]

    def get_logs(self, job_id: str, tail: int = 200) -> str:
        rec = self.get_job(job_id)
        if not rec:
            return ""
        runner = _get_runner()
        return runner.get_logs(job_id, Path(rec["log_file"]), tail)

    def zip_traces(self, job_id: str) -> Path:
        rec = self.get_job(job_id)
        if not rec:
            raise FileNotFoundError(job_id)
        out_dir = Path(rec["output_dir"])
        archive_base = out_dir.parent / f"{job_id}_traces"
        return Path(shutil.make_archive(str(archive_base), "zip", root_dir=out_dir))


MANAGER = JobManager()


# ---------------------------------------------------------------------------
# HTTP Handler
# ---------------------------------------------------------------------------

class APIHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, code: int, text: str) -> None:
        body = text.encode("utf-8", errors="replace")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)

        if path == "/v1/healthz":
            self._send_json(HTTPStatus.OK, {
                "status": "ok",
                "backend": BACKEND,
                "container_image": CONTAINER_IMAGE,
                "output_dir": str(OUTPUT_DIR),
            })
            return

        if path == "/v1/config":
            self._send_json(HTTPStatus.OK, load_default_config())
            return

        if path == "/v1/jobs":
            self._send_json(HTTPStatus.OK, {"jobs": MANAGER.list_jobs()})
            return

        if path.startswith("/v1/status/"):
            parts = path.split("/")
            if len(parts) >= 4:
                job_id = parts[3]
                job = MANAGER.get_job(job_id)
                if not job:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job {job_id} not found"})
                    return
                self._send_json(HTTPStatus.OK, job)
                return

        if path.startswith("/v1/jobs/"):
            parts = path.split("/")
            if len(parts) >= 4:
                job_id = parts[3]
                job = MANAGER.get_job(job_id)
                if not job:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job {job_id} not found"})
                    return

                if len(parts) == 4:
                    self._send_json(HTTPStatus.OK, job)
                    return

                if len(parts) == 5 and parts[4] == "logs":
                    tail = int(query.get("tail", ["200"])[0])
                    self._send_text(HTTPStatus.OK, MANAGER.get_logs(job_id, tail))
                    return

                if len(parts) == 5 and parts[4] == "trace":
                    if job["status"] in ("queued", "running"):
                        self._send_json(HTTPStatus.CONFLICT, {"error": f"Job is {job['status']}"})
                        return
                    zip_path = MANAGER.zip_traces(job_id)
                    data = zip_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", f'attachment; filename="{zip_path.name}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        if path == "/v1/config":
            cfg = load_default_config()
            cfg.update(body)
            AB_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            AB_CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            self._send_json(HTTPStatus.OK, cfg)
            return

        if path == "/v1/execute":
            job_type = body.pop("job_type", "ab-regression")
            job_id = body.pop("job_id", None)
            if job_type not in VALID_JOB_TYPES:
                self._send_json(HTTPStatus.BAD_REQUEST, {
                    "error": f"Unknown job_type: {job_type}",
                    "valid": sorted(VALID_JOB_TYPES),
                })
                return
            try:
                job = MANAGER.submit(job_type, body, job_id=job_id)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.ACCEPTED, job)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{datetime.now(timezone.utc).isoformat()}] {self.address_string()} - {fmt % args}", flush=True)


if __name__ == "__main__":
    load_default_config()
    server = ThreadingHTTPServer((HOST, PORT), APIHandler)
    print(f"arch-map-api listening on http://{HOST}:{PORT}  backend={BACKEND}", flush=True)
    server.serve_forever()
