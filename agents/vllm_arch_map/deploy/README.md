# OpenShift deployment

This Kustomize bundle deploys the profiling REST API in `kernel-smith`.
The API server is lightweight (no GPU, no root) and spawns K8s Jobs on demand
for GPU profiling. Each Job pulls the container image, runs the profiler,
streams results back, and is deleted on completion — releasing the GPU.

When NCU profiling is enabled, the API server automatically pauses DCGM
before the Job starts and resumes it after completion.

An administrator must install the cluster-scoped `arch-map-profiler` SCC
and the `arch-map-dcgm-pause` ClusterRole.
The SCC permits UID 0 and `SYS_ADMIN` only through a RoleBinding for the
dedicated `arch-map-api` service account; it does not permit privileged
containers, host namespaces, host ports, or host filesystem mounts. The
namespace allows the privileged Pod Security standard because `SYS_ADMIN`
exceeds baseline; the SCC supplies the narrower admission restrictions.
The service account mounts an API token so the API server can create and
monitor Jobs.

> **Security notes:**
>
> - **No authentication** — the Route exposes the API without auth. Anyone
>   with the URL can submit GPU jobs. Do not deploy on shared clusters
>   without adding authentication (e.g. OAuth proxy or network policy).
> - **No TLS** — the Route serves plaintext HTTP. Add `tls.termination: edge`
>   for production use.
> - **Elevated privileges** — spawned Job pods run as UID 0 with `SYS_ADMIN`.
>   This is intentionally required by Nsight Compute (NCU) for GPU kernel
>   profiling. The dedicated SCC restricts this to the `arch-map-api` service
>   account only. The API server itself runs without elevated privileges.

## Prerequisites

- Set `data.API_IMAGE` in `configmap.yaml` to a published image accessible
  to the cluster. Kustomize copies this value into the Deployment.
- Create a `kubernetes.io/dockerconfigjson` Secret named
  `kernel-smith-vllm-arch-map-pull-secret` in the `kernel-smith` namespace
  with registry credentials. This secret is not committed to Git — create it
  manually on each cluster.
- Choose a model and backend pair in `ab-config.yaml` supported by the GPU
  hardware.
- Ensure a GPU node has capacity for one `nvidia.com/gpu`, 2 CPU cores, and
  16 GiB memory. Spawned Jobs tolerate the `nvidia.com/gpu:NoSchedule` taint.

## API contract

| Endpoint | Method | Purpose |
|---|---|---|
| `/v1/healthz` | GET | Liveness/readiness probe |
| `/v1/status/<job_id>` | GET | Poll job state |
| `/v1/execute` | POST | Submit a job (`job_type`, optional `job_id` for idempotency) |
| `/v1/config` | GET/POST | Read or update default config |
| `/v1/jobs` | GET | List all jobs |
| `/v1/jobs/<job_id>/logs` | GET | Tail job logs |
| `/v1/jobs/<job_id>/trace` | GET | Download trace archive (zip) |

## Job lifecycle

```
POST /v1/execute
  │
  ├── Pause DCGM (if ncu: true)
  ├── Create K8s Job manifest
  ├── kubectl apply
  ├── Wait for pod to start
  ├── Stream pod logs → runner.log
  ├── Delete Job (GPU released)
  └── Resume DCGM
```

## Operations playbook

### 1. Create the pull secret

```bash
oc -n kernel-smith create secret docker-registry kernel-smith-vllm-arch-map-pull-secret \
  --docker-server=<registry> \
  --docker-username=<username> \
  --docker-password=<password>
```

### 2. Build and push image

The Containerfile clones from GitHub at build time, so push code changes first.

```bash
# Commit and push code changes
git add <changed files>
git commit -m "your message"
git push origin main

# Build the container image (use --platform linux/amd64 on Mac)
cd agents/vllm_arch_map
podman build --platform linux/amd64 -f Containerfile.nvidia \
  -t <registry>/<image>:latest .
podman push <registry>/<image>:latest
```

### 3. Deploy (first time)

```bash
oc apply -k agents/vllm_arch_map/deploy/
oc rollout status deployment/arch-map-api -n kernel-smith --timeout=15m
```

### 4. Update (after image push)

```bash
# Restart the API pod to pull the new image
oc -n kernel-smith delete pod -l app=arch-map-api

# Wait for it to come back
oc -n kernel-smith get pods -l app=arch-map-api -w
```

### 5. Verify health

```bash
HOST=$(oc get route arch-map-api -n kernel-smith -o jsonpath='{.spec.host}')
curl -s http://$HOST/v1/healthz | python3 -m json.tool
```

Confirm `"status": "ok"` and `"backend": "k8s"`.

### 6. Submit a job

```bash
curl -s -X POST http://$HOST/v1/execute \
  -H 'Content-Type: application/json' \
  -d '{"job_type": "ab-regression"}' | python3 -m json.tool
```

### 7. Monitor

```bash
# Check job status
curl -s http://$HOST/v1/status/<job_id> | python3 -m json.tool

# Tail runner log (streams live profiler output)
oc -n kernel-smith exec deploy/arch-map-api -- \
  tail -f /work/out/<job_id>/runner.log

# Or watch the K8s Job pod directly
oc -n kernel-smith logs job/<job_id> -f

# Tail logs via API
curl -s "http://$HOST/v1/jobs/<job_id>/logs?tail=20"
```

### 8. Download results

```bash
# Copy job output to local machine
oc -n kernel-smith cp deploy/arch-map-api:/work/out/<job_id> ./<job_id>
```

### Update config (no rebuild needed)

`ab-config.yaml` and `configmap.yaml` are applied at deploy time, not baked
into the image. Edit them locally, then:

```bash
oc apply -f agents/vllm_arch_map/deploy/ab-config.yaml
oc apply -f agents/vllm_arch_map/deploy/configmap.yaml
oc rollout restart deployment/arch-map-api -n kernel-smith
```

### Tear down

```bash
oc delete -k agents/vllm_arch_map/deploy/
```

## Notes

- Use `http://` not `https://` — the route has no TLS configured.
- The image uses `imagePullPolicy: Always`, so a rollout restart pulls the
  latest tag.
- Build with `--platform linux/amd64` on ARM machines (Mac) — the cluster
  runs x86_64.
- DCGM pause/resume is automatic when `ncu: true`. If DCGM is not running
  on the cluster, it is skipped gracefully.
- The API server does not need a GPU — it creates K8s Jobs that request GPUs
  and release them on completion.
- Jobs are deleted after completion. Logs are captured in runner.log on the
  API server's PVC.
