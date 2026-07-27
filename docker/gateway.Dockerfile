# syntax=docker/dockerfile:1.7
ARG PYTHON_BASE
FROM --platform=linux/arm64 ${PYTHON_BASE}
ARG PYTHON_BASE

RUN case "${PYTHON_BASE}" in *@sha256:[0-9a-f][0-9a-f]*) ;; *) exit 64 ;; esac

RUN python3.12 -m pip install --no-cache-dir --only-binary=:all: \
      annotated-types==0.8.0 \
      anyio==4.14.2 \
      certifi==2026.7.22 \
      distro==1.9.0 \
      h11==0.16.0 \
      httpcore==1.0.9 \
      httpx==0.28.1 \
      idna==3.18 \
      jiter==0.16.0 \
      openai==2.48.0 \
      pydantic==2.13.4 \
      pydantic-core==2.46.4 \
      sniffio==1.3.1 \
      tqdm==4.69.1 \
      typing-extensions==4.16.0 \
      typing-inspection==0.4.2 \
    && python3.12 -m pip check

RUN mkdir -p \
      /srv/gateway \
      /tmp/home \
      /usr/local/lib/python3.12/site-packages/rsi \
      /usr/local/lib/python3.12/site-packages/rsi_gateway \
    && chmod 0755 /srv/gateway /tmp/home

COPY --chmod=0444 src/rsi/__init__.py \
  src/rsi/budget.py \
  src/rsi/container_gateway.py \
  src/rsi/gateway.py \
  src/rsi/models.py \
  src/rsi/openai_upstream.py \
  /usr/local/lib/python3.12/site-packages/rsi/
COPY --chmod=0444 src/rsi_gateway/__init__.py \
  src/rsi_gateway/__main__.py \
  /usr/local/lib/python3.12/site-packages/rsi_gateway/
COPY --chmod=0555 docker/gateway_entrypoint.py /usr/local/bin/rsi-gateway
COPY --chmod=0555 docker/load_secret_entrypoint.py /usr/local/bin/rsi-load-secret
COPY --chmod=0555 docker/export_usage_entrypoint.py /usr/local/bin/rsi-export-usage

LABEL org.opencontainers.image.title="Clean DGM v1 model gateway" \
      org.opencontainers.image.description="Trusted budgeted provider gateway" \
      rsi.image.role="gateway"

ENV HOME=/tmp/home \
    LANG=C.UTF-8 \
    PATH=/usr/local/bin:/usr/bin:/bin \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    PYTHONNOUSERSITE=1

USER 65532:65532
WORKDIR /srv/gateway
CMD ["/usr/local/bin/python3.12", "-I", "-m", "rsi_gateway"]
