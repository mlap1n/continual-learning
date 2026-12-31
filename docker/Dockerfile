FROM ghcr.io/astral-sh/uv:0.13.9 AS uv
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04@sha256:92906d87596d638d35015c6353053121bd299d25943b875763321653884ba924

LABEL org.opencontainers.image.title="Continual Learning"
ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/swift \
    PATH=/opt/swift/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
COPY requirements.lock /tmp/requirements.lock
RUN uv venv --python /usr/bin/python3 /opt/swift \
    && uv --no-cache pip sync --python /opt/swift/bin/python /tmp/requirements.lock \
    && uv pip check --python /opt/swift/bin/python \
    && rm /tmp/requirements.lock
WORKDIR /workspace
