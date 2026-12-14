# Docker + `visionforge doctor` — analysis & plan

> Status: **both parts shipped** — `visionforge doctor` (ADR-042 slice 1) and the
> multi-stage image + compose (ADR-071/072), built and run on real hardware; the
> verification tables and the one remaining unverified item are at the end of
> this file. It deliberately stays inside the local-only philosophy: this is
> about *removing install friction and making runs reproducible*, not about
> turning VisionForge into a cloud service.

## Problem

The single biggest onboarding friction is the PyTorch install: torch/torchvision
are user-managed per hardware (ADR-005) because no resolver can pick the right
CUDA build, and picking wrong silently lands a CPU-only or broken environment.
This bit us in this very session — the sandbox couldn't get the right wheel.
Two complementary fixes, neither of which compromises local-only:

1. **A Docker image** that bundles the correct torch build — one command, no
   install dance, reproducible across machines.
2. **A `visionforge doctor` command** for users who run bare-metal and want the
   *exact* pip command for their GPU instead of guessing.

Explicitly out of scope (and why): **Kubernetes / cloud orchestration.** For a
single local GPU this is complexity with no payoff — problem-driven tooling, not
resume-driven. If multi-job queueing on one machine is ever wanted, a lightweight
job queue (RQ/SQLite) is the right tool, not k8s.

## Part 1 — `visionforge doctor` ✅ shipped

A CLI subcommand: `visionforge doctor` (logic in `utils/doctor.py`, subparser in
`__main__.py`).

Behaviour:
- Detect GPU + driver via `nvidia-smi` (parse "CUDA Version: 12.x" from its
  header). Handle "no nvidia-smi" → recommend the CPU build.
- Map the detected driver CUDA version to the nearest supported wheel index
  (`cu126` / `cu128` / `cu130` / `cpu`) — the same set wired in
  `pyproject.toml [tool.uv.sources]`. Thresholds in `utils/doctor.py`: driver
  CUDA < 12.0 or none → `cpu`; 12.0–12.7 → `cu126`; 12.8–12.9 → `cu128`;
  13.0+ → `cu130`. The `cu118`/`cu121`/`cu124` extras were removed (ADR-209).
- Print the **exact** install commands, in two steps (`build_install_command`
  in `utils/doctor.py`, ADR-107): `pip uninstall -y torch torchvision`, then
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/<tag>`.
  Installing the `[cu128]` extra does not swap a CPU torch already pulled in by
  ultralytics/timm: pip reports "Requirement already satisfied".
- `--fix` flag: optionally run the install (with confirmation), never silently.
- Also report: Python version vs `requires-python`, whether torch is
  importable and CUDA-visible, and a one-line verdict.

Why first: it's a self-contained CLI addition (no new heavy deps), CPU-CI
testable by mocking `nvidia-smi` output, and it directly serves the
"facilitate requirements" goal. Lives in `__main__.py` / a `utils/doctor.py`.

## Part 2 — Docker image

Goal: `docker run --gpus all -p 8000:8000 visionforge` boots the GUI with a
working GPU torch, no host install beyond the NVIDIA driver + container toolkit.

Design:
- **Base**: an `nvidia/cuda:<ver>-runtime-ubuntu22.04` image matching a supported
  wheel (one default CUDA, `cu128`; the rebuild path for others is a build arg,
  see "Current behaviour" below).
- **Python 3.13** installed in-image (the newest supported version; the floor is 3.12).
- **Multi-stage build**: stage 1 builds the React SPA (`npm run build` →
  `gui/static`); stage 2 is the runtime with the Python package + the matching
  torch wheel baked in. Keeps the final image lean (no Node in runtime).
- **GPU passthrough**: documented `--gpus all` (needs `nvidia-container-toolkit`
  on the host — that's the one thing that stays the user's responsibility, like
  the driver).
- **Volumes**: mount the user's datasets read-only and `outputs/` read-write so
  runs persist outside the container and no user data is baked into the image.
- **CPU image variant**: a `cpu` build target for machines without a GPU.
- **`docker-compose.yml`**: the common case (GUI on :8000, dataset + outputs
  volumes, `deploy.resources.reservations.devices` for the GPU) so the user runs
  `docker compose up`.

What stays the user's job: installing the NVIDIA driver and
`nvidia-container-toolkit` on the host. The image can't ship those.

## Implementation order
1. `visionforge doctor` (+ tests mocking `nvidia-smi`) — ship standalone.
2. `Dockerfile` (multi-stage, GPU default) + `.dockerignore`.
3. `docker-compose.yml` (GPU) + a documented CPU override.
4. README "Run with Docker" section; ADR-042 already records the decision.
5. (Optional, later) publish a built image to a registry so users skip the build.
   **Not done:** no image is published; nothing in the Dockerfile, compose files
   or CI pushes one. The only route is building from a repository checkout.

## Open questions for the agent team
- Which CUDA base tag is the sensible default? Pick one, document the rebuild
  path for the others — don't try to ship all in one image. (Answered below:
  `cu128`.)
- Bake a default model/weights cache, or always download on first run? (Leaning:
  download on first run, keep the image lean.)
- Does `tkinter` (native folder picker, ADR-018) work headless in the container?
  If not, the GUI folder-picker degrades to manual path entry inside Docker —
  document it, or gate the picker on a "not containerized" check.

---

## Part 2 status — 2026-07-29

**Built, run and verified** (CPU variant). The first build failed and the
first run failed differently — see ADR-071 for what that exposed. The GPU
variant remains unverified: this machine's Docker has no GPU passthrough
configured.

Shipped: `Dockerfile` (multi-stage), `.dockerignore`, `docker-compose.yml`,
README section, and the containerized folder-picker behaviour with tests.

### The open questions, answered

- **Which CUDA base?** None, exclusively. Shipping one image per CUDA version is
  a maintenance tax, and picking a single one strands everybody else — so
  `CUDA_TAG` / `BASE_IMAGE` are build args (default `cu128` /
  `nvidia/cuda:12.8.1-runtime-ubuntu22.04`), and `VARIANT=cpu` gives the CPU
  build from the same file. (This first read `cu124` / `CUDA_IMAGE`; see the
  cu128 note below.)
- **Bake a weights cache?** No — download on first run, keep the image lean. A
  baked cache would grow the image by hundreds of MB to save a one-time
  download that most users make once per model anyway.
- **Does the tkinter picker work headless?** It cannot: there is no display in
  the container. It already degraded without crashing (Tk raises, the route
  catches), but the message read like a bug. The image sets
  `VISIONFORGE_CONTAINER=1` and the route now checks it *before* touching Tk,
  returning "o seletor nativo não abre dentro do container — digite o caminho
  montado, por exemplo /work/datasets/meu-dataset". Two tests pin both
  branches.

### Verified on the CPU image

| Check | Result |
|---|---|
| `docker build` (CPU variant) | ✅ 2.36 GB on disk / 509 MB compressed |
| `uv python install 3.13` in-image | ✅ |
| SPA copied from the web stage | ✅ 42 files |
| `visionforge selftest --quick` inside | ✅ 5/5 |
| `GET /api/system/info` on the published port | ✅ `version: 0.1.0`, `platform: Linux` |
| SPA served at `/` | ✅ 200 text/html |
| Headless folder picker explains itself | ✅ names the mounted path |
| Runs as uid 1000, workdir `/work` | ✅ |

The CPU image dropped from **6.01 GB to 2.36 GB on disk** once `BASE_IMAGE`
let it start from `ubuntu:22.04` instead of inheriting the CUDA runtime — a
2.5x cut for a variant that never loads a driver library.

Two size numbers exist and answer different questions: `docker images` reports
the unpacked size on disk (2.36 GB), `docker image inspect .Size` the sum of
compressed layer blobs, i.e. the download (509 MB). Comparing one against the
other overstates the win, which is how this first got written down as 12x.

### Verified on the GPU image (cu128, RTX 5060 Ti)

| Check | Result |
|---|---|
| `docker run --gpus all` sees the card | ✅ RTX 5060 Ti, driver 610.53 |
| `torch.cuda.is_available()` | ✅ |
| A kernel actually launches | ✅ 512×512 matmul on device |
| `arch_list` covers this card | ✅ sm_75 … sm_120, capability (12, 0) |
| `visionforge selftest --quick` | ✅ 5/5 |
| `visionforge doctor` inside | ✅ "GPU usable via torch; nvidia-smi not on PATH" |

The last row is the ADR-066 fix paying off in the case it was written for: the
CUDA *runtime* image does not ship `nvidia-smi`, so a doctor that trusted only
that probe would have told a working GPU container to install the CPU wheel.

Size: 18.4 GB on disk / 6.56 GB compressed. CUDA is expensive; the CPU variant
exists precisely so nobody pays that who does not need to.

**cu128 became the default.** Its kernels span sm_75 (Turing) through sm_120
(Blackwell) — strictly more hardware than cu124, which ships no sm_120 kernel
and therefore imports fine, reports the GPU, and fails at the first kernel
launch on any RTX 50-series card. `cu128` was also missing from the project's
hardware extras and from `doctor`'s thresholds, so that misconfiguration was
being actively recommended to those users.

### Still unverified

- Files written into a mounted `outputs/` being usable from a Linux host (uid
  1000 maps cleanly there; Docker Desktop on Windows virtualizes ownership, so
  testing it here would not prove the Linux case).

---

## Current behaviour (Dockerfile + docker-compose.yml on `development`)

Each line is read from the file named in brackets. Doctor/ADR numbers are
context, not a source for the Docker facts.

**Build args** [`Dockerfile`]
- `BASE_IMAGE` — whole image reference, default
  `nvidia/cuda:12.8.1-runtime-ubuntu22.04`. Declared before the first `FROM`
  (an `ARG` used in `FROM` must be global).
- `CUDA_TAG` — default `cu128`; selects the PyTorch wheel index
  `https://download.pytorch.org/whl/${CUDA_TAG}`. `cpu` is also an index name.
- `VARIANT` — default `gpu`; only stamped as the label `com.visionforge.variant`.
  It does not change what is installed; `CUDA_TAG` and `BASE_IMAGE` do.
- `EXTRAS` — default `detection,timm,optuna,tensorboard,server`.
- `VF_VERSION` — default `dev`; label `org.opencontainers.image.version`.

**Accepted CUDA tags.** The Dockerfile does not validate `CUDA_TAG`: any value
that is a PyTorch index path works. The tags the repo supports are the extras
in `pyproject.toml` and indexes under `[tool.uv.index]`: `cpu`, `cu126`,
`cu128`, `cu130`. `cu118`, `cu121`, `cu124` are not supported (ADR-209).
`CUDA_TAG` and `BASE_IMAGE` must be changed together; the Dockerfile header
documents the `cu126` and `cpu` examples. Compose pins only `cu128` and `cpu`.
Inference: a `cu130` build needs a matching `nvidia/cuda:13.0.x-runtime` base;
no file in the repo builds it, and it was not tested.

**How torch is chosen.** Not through the `pyproject.toml` extras. The image
creates `/opt/venv` (Python 3.13 via `uv python install 3.13`; the floor in
`pyproject.toml` is `>=3.12`) and installs `torch>=2.3` and `torchvision>=0.18`
with `--extra-index-url .../whl/${CUDA_TAG}` and
`--index-strategy unsafe-first-match`, so torch stays the `+cpu`/`+cuXXX` build
and a package whose needed version is absent from that index (setuptools) falls through to PyPI.
The package is then installed with `.[${EXTRAS}]` plus `opentelemetry-api<1.46`.
The `cpu`/`cuXXX` extras are not used in the image. Core `dependencies` do not
include torch (ADR-005).
Note: the floors `torch>=2.3`/`torchvision>=0.18` are looser than the extras
(`>=2.13`/`>=0.28`, and `>=2.10`/`>=0.25` for `cu128`); the Dockerfile pins are
being handled in another branch (`fix/dockerfile-pins`) and are out of scope here.

**Services** [`docker-compose.yml`]
- `visionforge` (default): `CUDA_TAG: cu128`, `BASE_IMAGE:
  nvidia/cuda:12.8.1-runtime-ubuntu22.04`, image `visionforge:cu128`, GPU
  reservation `driver: nvidia`, `count: all`.
- `visionforge-cpu` (profile `cpu`): `CUDA_TAG: cpu`, `BASE_IMAGE: ubuntu:22.04`,
  `VARIANT: cpu`, image `visionforge:cpu`, no GPU reservation.
- Commands: `docker compose up visionforge` (GPU) and
  `docker compose up visionforge-cpu` (CPU; naming a profiled service enables
  its profile). Do not use `docker compose --profile cpu up`: `visionforge` has
  no `profiles`, so Compose always enables it and both services start. The
  comment at the top of `docker-compose.yml` recommends that form; it is
  inaccurate (inference from Compose profile semantics; Docker was not run).
  Both services publish `8000:8000`, so they cannot run at the same time.

**Port.** Container `EXPOSE 8000`; `CMD visionforge gui --host 0.0.0.0 --port
8000` (0.0.0.0 so the published port is reachable). Compose maps `8000:8000`.

**Volumes** [`docker-compose.yml`; the `Dockerfile` creates only `/work/outputs`,
`/work/datasets`, `/work/user_models`, `/work/user_tasks`, not the named-volume
path below]
- `./datasets` → `/work/datasets` read-only.
- `./outputs` → `/work/outputs` read-write.
- `./user_models` → `/work/user_models`, `./user_tasks` → `/work/user_tasks`
  (read-write).
- named volume `visionforge-config` → `/home/forge/.visionforge` (saved
  provider API keys).

**Runtime user.** uid 1000 `forge`, workdir `/work`; `VISIONFORGE_CONTAINER=1`
is set in the image and in compose.

**What does not exist**
- No published image: nothing pushes to a registry; build from a checkout.
- No `nvidia-driver` or `nvidia-container-toolkit` in the image; the host owns
  both. The CUDA *runtime* base also has no `nvidia-smi` (see `doctor` note above).
- No baked weights or datasets; weights download on first run.
- No native folder picker inside the container (no display); type the mounted path.
- No compose file for multi-user server mode here; that is
  `deploy/server/docker-compose.yml` (`docker compose -f
  deploy/server/docker-compose.yml up --build`), a separate setup not covered
  by this document.
- No CI job uses the root `docker-compose.yml`, and none pushes an image. The
  root `Dockerfile` is built (CPU variant: `CUDA_TAG=cpu`,
  `BASE_IMAGE=ubuntu:22.04`, `VARIANT=cpu`, `load: true`, no push) by the
  `server-proxy.yml` job, which also triggers on changes to `Dockerfile` and
  `.dockerignore`. That job builds only the CPU variant (other workflows not checked for a GPU build).
- Docker was not run for this update; the verification tables above are from
  the earlier build, not rerun.
