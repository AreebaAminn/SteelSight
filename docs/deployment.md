# SteelSight deployment guide

**Status (2026-12-20)** — Milestone 21 local Linux/amd64 container build, inference and React dashboard testing passed. See [testing results](research/milestone-21-results.md). Public inference release remains subject to the release gates below.

## Architecture

```mermaid
flowchart LR
    Browser["React dashboard<br/>static Vite assets"] -->|"HTTPS JPEG/PNG"| Edge["HTTPS gateway<br/>rate and connection limits"]
    Edge -->|"POST /api/predict"| API["FastAPI · one worker<br/>admission and decoding"]
    API --> Detector["Frozen Faster R-CNN<br/>PyTorch CPU or local CUDA"]
    Private["Private read-only<br/>checkpoint and manifest"] --> Detector
    Detector --> API
    API -->|"Original-coordinate JSON and PNG preview"| Browser
```

Serve `frontend/dist/` from Cloudflare-compatible static hosting and run the inference API on a separate Linux/amd64 container host. Same-origin routing (static assets plus an HTTPS reverse proxy for `/api/*`) is preferred when the host supports it. Separate frontend and API origins use explicit CORS and a configured public API origin. Vite's local proxy remains the development entry point. An inspection accepts a single image and uses the frozen transform, score floor, NMS, cap and application cutoff from the [release specification](release-candidate.json).

## Local verification

Use the existing Python 3.11 PyTorch/TorchVision CUDA environment. Install only the web and test extras, which pin the updated FastAPI stack. Node.js 24.15.0 and the frontend lockfile were used for verification.

```powershell
Set-Location D:\Projects\SteelSight
& .\.venv\Scripts\python.exe -m pip install -e '.[web,web-test,web-benchmark]'
& .\.venv\Scripts\python.exe -m uvicorn steelsight.web.app:app --host 127.0.0.1 --port 8000
```

In another PowerShell terminal:

```powershell
Set-Location D:\Projects\SteelSight\frontend
npm.cmd ci
npm.cmd run dev
```

Open http://127.0.0.1:5173. Use an original or appropriately licensed image. The local diagnostic in the [README](../README.md) reports native confidence scores when an upload returns zero detections.

## Private model provisioning

Copy only the exact frozen artifacts into a private, access-controlled storage location that the operator is authorized to use. Keep the original filenames and bytes. Verify the SHA-256 values before mounting them and restrict write access to trusted administrators.

| Private artifact path (relative to project root) | SHA-256 |
| --- | --- |
| `artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt` | `bfd835b62ef18cfd9b5ebd519f8abece28526bb71ca5804dbb1f76718fba2046` |
| `data/processed/NEU-DET/splits/seed-42.json` | `27b3800096f8e821b2a22fcba55054a90f8d268d3a2ccce84945ca549fccbdc4` |
| Tracked `docs/release-candidate.json` | `58779da46380570732d0bf7baed8400615b780b6c3a558e66b6a4c711931689c` |

The manifest is read for its checksum only. The inference container needs no NEU-DET JPEGs or XML labels, experiment histories or pretrained download caches. The service validates the frozen selection, both artifact hashes, checkpoint metadata, FP32 model transform and native filtering. It loads the trusted checkpoint with `weights_only=True` and holds one evaluation-mode detector. There is no upload-to-checkpoint or file-browsing endpoint.

Provision from an operator-managed encrypted volume or private artifact store, using the host's identity/secret management. Do not include access tokens in Docker build arguments, the image, environment example files or the frontend. The service can start with absent artifacts and report not ready. Failed checksum or configuration verification never substitutes another model.

## Backend container

The [Dockerfile](../Dockerfile) targets Linux/amd64, using a digest-pinned Python 3.11.16 Debian slim base, an exact [runtime dependency list](../deployment/requirements-cpu.txt) and the official CPU-only PyTorch 2.11.0 and TorchVision 0.26.0 wheels. The .dockerignore admits only the necessary Python source, dependency file and frozen JSON specification. Build-time import and CPU NMS checks are included. The runtime executes as UID/GID 10001 and supports read-only filesystem and artifact mounts. Local CUDA inference continues through the existing environment. [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/) · [Docker reproducible builds](https://docs.docker.com/build/building/reproducible-builds/)

The following commands reproduce the successful local Docker test. Keep the host port bound to loopback during review.

```powershell
Set-Location D:\Projects\SteelSight
docker build --platform linux/amd64 -t steelsight-api:milestone-21 .

$checkpoint = (Resolve-Path 'artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt').Path
$manifest = (Resolve-Path 'data/processed/NEU-DET/splits/seed-42.json').Path
Get-FileHash $checkpoint, $manifest, 'docs/release-candidate.json' -Algorithm SHA256

docker run --rm --name steelsight-api-review --platform linux/amd64 `
  --publish 127.0.0.1:8000:8000 --cpus 2 --memory 2g --memory-swap 2g `
  --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m --cap-drop ALL `
  --security-opt no-new-privileges --pids-limit 128 `
  --mount "type=bind,source=$checkpoint,target=/app/artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt,readonly" `
  --mount "type=bind,source=$manifest,target=/app/data/processed/NEU-DET/splits/seed-42.json,readonly" `
  steelsight-api:milestone-21
```

Ensure the mounted files are readable by UID 10001. On the Linux host, use a dedicated private mount directory and appropriate ownership. Local Linux/amd64 testing passed with 2 CPUs and 2 GiB memory. Retain this allocation as the starting point for qualification on the intended deployment host. Avoid multiple Uvicorn workers because each loads its own model and maintains an independent admission limit. [Docker resource constraints](https://docs.docker.com/engine/containers/resource_constraints/)

Check startup, model identity and resources in another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/live
Invoke-RestMethod http://127.0.0.1:8000/api/ready
Invoke-RestMethod http://127.0.0.1:8000/api/model
docker stats --no-stream steelsight-api-review
docker inspect --format '{{json .State.Health}}' steelsight-api-review
```

Docker's health check uses readiness, with a 60-second startup grace period. The liveness endpoint returns HTTP 200 once ASGI startup completes, including when model initialization failed. Readiness returns 503 until a verified detector is available. The existing `/api/health` returns a readiness status object for the frontend. Allow for image pull and process initialization in the platform startup deadline. Inspect logs on any readiness failure.

## Configuration

| Variable | Development default | Container / production |
| --- | --- | --- |
| `STEELSIGHT_ENV` | `development` | `production` (disables interactive API docs) |
| `STEELSIGHT_ROOT` | Current directory | `/app` |
| `STEELSIGHT_DEVICE` | `auto` | `cpu` |
| `STEELSIGHT_ALLOWED_ORIGINS` | Two loopback Vite origins | Empty for same-origin, or comma-separated exact HTTPS origins |
| `STEELSIGHT_ALLOWED_HOSTS` | Unrestricted local dev | `localhost,127.0.0.1`, add approved API/gateway hostnames without ports |
| `STEELSIGHT_PREDICTIONS_PER_MINUTE` | 60 | 12 admissions per minute per process |
| `STEELSIGHT_UPLOAD_TIMEOUT_SECONDS` | 20 | 20 |
| `STEELSIGHT_PREDICTION_TIMEOUT_SECONDS` | 60 | 60 |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | Environment default | 2 each |
| `VITE_API_BASE_URL` | Empty | Empty for same-origin, or HTTPS API origin |

Use [the backend environment example](../deployment/.env.example) with Docker's `--env-file` or your host's runtime variables. Retain loopback in the allowed host list for the container health check. Invalid values fail configuration validation. Device selection may explicitly require CUDA for local inference. None of these variables can override the frozen model or its confidence settings.

## Frontend build and hosting

Use the Vite build output as the static release. `VITE_API_BASE_URL` is a public build-time value containing only an origin, for example the actual approved `https://api.example.com`. It may be empty if the gateway serves `/api` at the frontend's origin. Production builds reject an HTTP or loopback API origin and URLs containing paths, credentials, query strings or fragments.

```powershell
Set-Location D:\Projects\SteelSight\frontend
# For local preview or a same-origin gateway:
$env:VITE_API_BASE_URL = ''
npm.cmd ci
npm.cmd run build
npm.cmd run preview
```

For a later Cloudflare Pages release, set root directory to `frontend`, `NODE_VERSION` to `24.15.0`, `SKIP_DEPENDENCY_INSTALL` to `1`, build command to `npm ci && npm run build`, and output directory to `dist`. Set `VITE_API_BASE_URL` to the approved HTTPS API origin for split-origin hosting and include the corresponding frontend origin in backend CORS. For same-origin routing, configure the gateway to forward `/api/*` before serving static files. A static host alone cannot run the Python detector.

The generated `dist/_headers` sets clickjacking, MIME-sniffing, permissions and referrer protection plus a Content Security Policy limited to the selected API origin, local scripts and image previews. It permits inline styles for bounding-box coordinates. Pages applies these headers to static responses. If an alternative static host is used, configure equivalent headers there. [Cloudflare build configuration](https://developers.cloudflare.com/pages/configuration/build-configuration/) · [Custom headers](https://developers.cloudflare.com/pages/configuration/headers/)

## Request security and operational limits

- The application accepts JPEG and PNG bytes only, rejects malformed or animated images, and checks both the streaming 10 MiB body limit and decoded dimensions (4096 px per side and 8 MP total). Decoding and EXIF orientation use the existing Pillow path.
- Admission is limited to one request before reading its body, continuing through decoding, inference, encoding and ASGI response transmission. Busy requests return HTTP 429 and a retry hint. The bounded process-wide sliding window rejects requests beyond the configured count per minute.
- The upload deadline returns 408 and the prediction deadline returns 504. An active native inference cannot be safely forcibly interrupted in the Python thread, so a timed-out request keeps its slot until the worker exits. The browser also enforces a 10-second model/status timeout and a 100-second inspection timeout. The container uses one worker, a 16-connection/task concurrency guard and a 5-second keep-alive timeout. A process-level startup or stuck-worker failure calls for an operator/supervisor restart.
- Production CORS allows explicit HTTPS origins and the host allowlist rejects unapproved Host headers. CORS is a browser policy. Place the container behind an HTTPS gateway that independently enforces request size, header and body read deadlines, per-client and global rate limits, bandwidth/response time limits, and a connection cap. Keep the origin server inaccessible directly from the internet. Disable caching on all API routes, including errors.
- API responses include `Cache-Control: no-store` and safe client-facing errors. The service does not persist uploads, expose checkpoint or dataset paths, accept filenames on prediction endpoints, or execute user code. Logs must avoid user image bodies, base64 previews and credentials.
- The global process limit protects the detector; it is not a fairness or multi-replica quota system. Use an edge per-client limit and abuse controls before public anonymous access, with a controlled or authenticated demo during qualification. Keep a bounded disk/memory allowance and monitor OOMs, latency, 429/504 rates and response egress.

## CPU feasibility measurements

### Windows in-process benchmark

Run the reproducible benchmark on the Windows development machine or a qualified Linux host with the optional benchmark/test extras:

```powershell
Set-Location D:\Projects\SteelSight
& .\.venv\Scripts\python.exe scripts/benchmark_cpu_deployment.py --threads 2 --output artifacts/benchmarks/milestone-21-cpu-rerun.json
```

The final local report is `artifacts/benchmarks/milestone-21-cpu-final.json` (Git-ignored). The experiment used an Intel Core i7-11800H (8 physical/16 logical cores, 16,085 MiB system RAM), Windows, Python 3.11.0, the installed PyTorch 2.11.0+cu128 and TorchVision 0.26.0+cu128 wheels **executing on CPU**, with two intra-op and eight inter-op threads. It generated deterministic JPEGs (seed 42, quality 85) in memory and ran the production ASGI application through TestClient. Measurements include response JSON parsing and resource use of the test client in the same process; network/TLS are excluded. No dataset samples or AP evaluation were involved.

| CPU phase | Detector / initialization | Application | Peak sampled RSS |
| --- | ---: | ---: | ---: |
| Model startup (after imports) | 0.365 s | 0.382 s | 801 MiB |
| First 200 × 200 request | 166.9 ms | 175.3 ms | 802 MiB |
| 200 × 200, five requests | 163.6 ms median | 173.9 ms median | 805 MiB |
| 4000 × 2000, three requests | 258.9 ms median | 1199.0 ms median | 1188 MiB |

The operating-system lifetime peak working set was 1210.3 MiB. The largest sampled increase over pre-request RSS was 311.4 MiB during an 8-MP request. Its JPEG was approximately 6 MB and its original-resolution base64 PNG JSON response approximately 34 MB. The service reported CPU ready and readiness HTTP 200. RSS is resident working-set memory sampled every 10 ms, so unsampled instantaneous peaks are possible. The startup excludes Python and library imports and benefits from the local filesystem cache.

### Linux/amd64 Docker smoke test

The container build and runtime checks passed on source revision `ba9ed8230a5bcb3b2e74b85f7a989063ca2d09f5`, with the frozen checkpoint and manifest SHA-256 hashes verified.

| Observation | Result |
| --- | --- |
| Container allocation | 2 CPUs, 2 GiB memory |
| Model initialization | 1.29 s |
| 200 × 200 scratches prediction | 1 detection, 97.57% confidence |
| 4000 × 2000 prediction | 1 detection, 202.18 ms reported inference time |
| Memory after the large-image test | 506.9 MiB / 2 GiB |
| Final health / `OOMKilled` | Healthy / `false` |
| React dashboard and annotated PNG/JSON export contents | Passed / verified |
| Test container shutdown | Successful |

Docker memory usage is a post-request snapshot. The initialization and inference timings are individual observations. Peak container memory, repeated latency distributions and end-to-end request timing remain unmeasured on Linux. See the [Milestone 21 results](research/milestone-21-results.md).

CPU inference is practical for a small, sequential portfolio demonstration on the measured laptop and passed the local 2-CPU/2-GiB Docker test. For qualification on the intended deployment host, retain the tested allocation as an initial sizing target and measure cold startup, peak container RSS/cgroup memory, concurrent connection backpressure, near-limit image requests and egress. The Windows working-set peak and Linux post-request snapshot use different resource measurement scopes. An exact minimum safe memory allocation remains unestablished. Costs depend on the selected host's CPU, memory, idle/startup policy, request limits, storage and egress. No price estimate or hosting plan was selected.

## Licensing and release gates

The [NEU dataset authors' page](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm) describes the 1,800 grayscale images, provides download links and requests citations. Review of the available local provenance and the author page did not establish terms permitting public redistribution of the particular NEU-DET snapshot or its trained derivative checkpoint. TorchVision's [software license](https://github.com/pytorch/vision/blob/v0.26.0/LICENSE) covers the library code and is insufficient to establish those dataset/weight rights. Obtain permission for the intended use and any redistribution, including hosting a private checkpoint for public inference. Keep the model, manifest, dataset and dataset-derived gallery private. Use original or explicitly licensed demonstration images and retain their provenance. Do not embed dataset examples or weights in the static assets.

The dependency review checked the pinned runtime releases against PyPI release vulnerability metadata. The web stack was updated to FastAPI 0.168.3, Starlette 1.11.2, Pydantic 2.14.4 and Uvicorn 0.58.0, and the CPU lock uses filelock 4.7.0. No advisories were listed for those releases in that check. The frozen PyTorch 2.11.0 release remains affected by [CVE-2025-3000](https://github.com/advisories/GHSA-rrmf-rvhw-rf47) involving TorchScript compilation, fixed in 2.13.0. The inference path uses trusted weights and ordinary eager TorchVision predictions; it does not accept user TorchScript. Torch 2.11's dependency constraint `setuptools<82` also prevents adopting the fixed versions for advisories [GHSA-h35f-9h28-mq5c](https://github.com/advisories/GHSA-h35f-9h28-mq5c), [GHSA-xmj3-9gf7-h52w](https://github.com/advisories/GHSA-xmj3-9gf7-h52w) and PYSEC-2026-3447 at this time. These concern packaging/build paths. The container resolves pinned binary wheels only and has no public package-install interface. Treat the remaining advisories as a security review item rather than changing the frozen detector's runtime silently.

Subsequent local Linux/amd64 Docker testing passed, including frozen artifact verification, both inspection requests, React dashboard integration, export content verification and final health checks. The container reported `OOMKilled: false` and stopped successfully. See the [Milestone 21 results](research/milestone-21-results.md). Registry/image scanning and qualification on the intended deployment host remain required before public launch. Confirm the configured gateway's limits and budget, apply the license review, and verify the actual container health and synthetic-image API response before exposure. The static frontend may be reviewed independently while model access remains private.

## Verification record

Initial local implementation verification on source revision `43a3439fca2ab12e74829d959ccc36bdcedb0765` with the Milestone 21 working-tree changes:

| Check | Result |
| --- | --- |
| Full Python regression suite | 156 passed (synthetic fixtures and mocks) |
| Frontend suite | 15 passed |
| TypeScript / Vite builds | Passed for same-origin and configured HTTPS API origin |
| npm audit | 0 reported vulnerabilities |
| Milestone 21 lint and focused mypy | Passed |
| Repository-wide lint and mypy | 27 lint diagnostics and 55 type diagnostics in existing research files |
| Local production-configured CPU API via the Vite preview proxy | HTTP 200 for static page, health/readiness/model and generated 200 × 200 prediction; 2 returned detections, confidence 0.30 |
| CUDA regression smoke | HTTP 200 and verified CUDA readiness on a generated 200 × 200 PNG; zero retained predictions at confidence 0.30 |
| Linux amd64 CPU wheel availability | Pinned Torch and TorchVision versions found in the official CPU index |
| Frozen specification, checkpoint, manifest | Exact SHA-256 matches |
| Git whitespace check | Passed |

The CPU proxy smoke's Uvicorn log reported 0.65 s for verified model initialization after process startup. Both preview servers were stopped after verification. The synthetic detections have no annotated ground truth. The new Starlette release emits a test-client deprecation warning for the existing HTTPX dependency; the regression suite still passes.

The subsequent Linux/amd64 Docker build, container runtime, dashboard integration and export content checks passed on source revision `ba9ed8230a5bcb3b2e74b85f7a989063ca2d09f5`. See the [Docker smoke test observations](#linuxamd64-docker-smoke-test) and [detailed results](research/milestone-21-results.md).

## Rollback

Tag the reviewed backend image by its source revision and retain its immutable registry digest, runtime environment and original private artifact pair. Retain the corresponding frontend build or hosting deployment identifier with its API origin. If readiness, error rate or resource usage deteriorates, disable ingress to the affected revision, restore the last verified image digest and matching frontend build, and confirm readiness and SHA-256 provenance before routing traffic again. All release configurations keep the original selected checkpoint and application confidence. If the issue concerns the model itself or distribution rights, disable the public inference route pending review.
