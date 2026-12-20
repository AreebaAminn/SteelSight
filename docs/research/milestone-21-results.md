# Milestone 21 - Deployment and portfolio testing

Date: 2026-12-20
Tested source commit: ba9ed8230a5bcb3b2e74b85f7a989063ca2d09f5

## Local Docker verification

| Check | Result |
| --- | --- |
| Linux/amd64 Docker build | Passed |
| Docker resource allocation | 2 CPUs, 2 GiB memory |
| Model initialization | 1.29 seconds |
| Frozen checkpoint and manifest SHA-256 verification | Passed |
| 200 × 200 scratches prediction | 1 detection, 97.57% confidence |
| 4000 × 2000 image prediction | 1 detection |
| Reported inference time for the 4000 × 2000 image | 202.18 ms |
| Container memory after the large-image test | 506.9 MiB / 2 GiB |
| Final container health | Healthy |
| `OOMKilled` | `false` |
| React dashboard integration | Passed |
| Annotated image and JSON export contents | Verified |
| Docker test container shutdown | Stopped successfully |

## Measurement interpretation

The initialization time and reported large-image inference time are individual measurements from the local smoke test. The 202.18 ms figure is the reported detector inference time. End-to-end request latency, a repeated latency distribution and cold-start variability remain unmeasured.

The 506.9 MiB memory figure is a snapshot taken after the large-image request, with a 2 GiB container limit. Peak memory during startup, inference and response generation remains unmeasured. The healthy final container status and `OOMKilled: false` confirm successful operation within the tested workload and resource allocation.

These inspections establish functional compatibility of the frozen model and dashboard in the Linux/amd64 container. The 97.57% confidence is an individual prediction score. Dataset-level detection accuracy is covered separately by the [independent evaluation report](milestone-19-results.md). The [Windows CPU benchmark](../deployment.md#cpu-feasibility-measurements) remains a separate, repeated measurement with a different environment and timing scope.

## Cleanup and repository verification

- Test container: steelsight-api-review.
- Container ID: d520b24c45bf.
- Container stopped successfully using docker stop.
- Working tree was clean before the documentation updates began.
- Branch: milestone/21-deployment-portfolio.

## Completion scope

Local container and frontend testing is complete. A 2-CPU, 2-GiB container successfully handled the tested images, including an 8-megapixel request. Resource qualification on the intended deployment host, registry/image scanning, dependency security review and artifact rights review remain public-release gates as described in the [deployment guide](../deployment.md).
