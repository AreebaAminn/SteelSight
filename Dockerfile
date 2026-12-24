# CPU-only Linux/amd64 deployment. Frozen artifacts are mounted at runtime.
FROM python:3.11.16-slim-bookworm@sha256:4b4c524dc3dce996864e030c7bd9c6b0e517597189fee48f48e05b499442444b

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    STEELSIGHT_ENV=production \
    STEELSIGHT_ROOT=/app \
    STEELSIGHT_DEVICE=cpu \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app
COPY deployment/requirements-cpu.txt /app/requirements-cpu.txt
RUN python -m pip install --only-binary=:all: pip==26.3.1 \
    && python -m pip install --only-binary=:all: --no-deps -r /app/requirements-cpu.txt \
    && python -m pip install --only-binary=:all: --no-deps \
       --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchvision==0.26.0+cpu \
    && python -m pip check

# Keep the frozen wheel layer intact. Refresh these pins from signed Bookworm
# security metadata together. Disable retries while bootstrapping APT 2.6.2.
RUN --mount=type=tmpfs,target=/var/lib/apt/lists \
    set -eu; \
    echo 'deb [signed-by=/usr/share/keyrings/debian-archive-keyring.gpg] https://deb.debian.org/debian-security bookworm-security main' > /tmp/security.list; \
    security_apt() { apt-get -o Acquire::Retries=0 -o Dir::Etc::sourcelist=/tmp/security.list -o Dir::Etc::sourceparts=- "$@"; }; \
    security_apt -o APT::Update::Error-Mode=any update; \
    DEBIAN_FRONTEND=noninteractive security_apt install -y --only-upgrade --no-remove --no-install-recommends \
        apt=2.6.2 libapt-pkg6.0=2.6.2 \
        ca-certificates=20250419~deb12u2 \
        libc6=2.36-9+deb12u15 libc-bin=2.36-9+deb12u15 \
        libpam-modules=1.5.2-6+deb12u3 libpam-modules-bin=1.5.2-6+deb12u3 \
        libpam-runtime=1.5.2-6+deb12u3 libpam0g=1.5.2-6+deb12u3 \
        libpcre2-8-0=10.42-1+deb12u2 \
        libssl3=3.0.22-1~deb12u2 openssl=3.0.22-1~deb12u2 \
        libzstd1=1.5.4+dfsg2-5+deb12u1 \
        login=1:4.13.1+dfsg1-0+deb12u1 passwd=1:4.13.1+dfsg1-0+deb12u1 \
        perl-base=5.36.0-7+deb12u4 \
        tzdata=2026f-0+deb12u1 \
        bsdutils=1:2.38.1-5+deb12u4 libblkid1=2.38.1-5+deb12u4 \
        libmount1=2.38.1-5+deb12u4 libsmartcols1=2.38.1-5+deb12u4 \
        libuuid1=2.38.1-5+deb12u4 mount=2.38.1-5+deb12u4 \
        util-linux=2.38.1-5+deb12u4 util-linux-extra=2.38.1-5+deb12u4 \
        zlib1g=1:1.2.13.dfsg-1+deb12u1; \
    apt-get clean; \
    rm /tmp/security.list

COPY src/steelsight /app/src/steelsight
COPY docs/release-candidate.json /app/docs/release-candidate.json
COPY deployment/logging.json /app/deployment/logging.json
RUN groupadd --gid 10001 steelsight \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /app --shell /usr/sbin/nologin steelsight \
    && mkdir -p /app/artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1 \
                /app/data/processed/NEU-DET/splits

USER 10001:10001
# Check imports and native CPU detection operators without loading a checkpoint.
RUN python -c "import torch, torchvision; from steelsight.web.app import app; assert torch.version.cuda is None; assert torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.]]), torch.tensor([0.9]), 0.5).tolist() == [0]"

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/api/ready', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "steelsight.web.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--limit-concurrency", "16", "--timeout-keep-alive", "5", "--timeout-graceful-shutdown", "90", "--no-proxy-headers", "--no-access-log", "--log-config", "/app/deployment/logging.json"]
