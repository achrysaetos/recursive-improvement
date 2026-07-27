# syntax=docker/dockerfile:1.7
ARG PYTHON_BASE
FROM --platform=linux/arm64 ${PYTHON_BASE}
ARG PYTHON_BASE

RUN case "${PYTHON_BASE}" in *@sha256:[0-9a-f][0-9a-f]*) ;; *) exit 64 ;; esac

RUN python3.12 -m pip install --no-cache-dir --only-binary=:all: \
      annotated-types==0.8.0 \
      jinja2==3.1.6 \
      markupsafe==3.0.3 \
      packaging==26.2 \
      pluggy==1.6.0 \
      pydantic==2.13.4 \
      pydantic-core==2.46.4 \
      pygments==2.20.0 \
      pytest==8.4.2 \
      typing-extensions==4.16.0 \
      typing-inspection==0.4.2 \
    && python3.12 -m pip check

RUN mkdir -p \
      /usr/local/lib/python3.12/site-packages/rsi \
      /tmp/home \
    && chmod 0755 /tmp/home \
    && test -x /bin/bash

COPY --chmod=0444 src/rsi/__init__.py \
  src/rsi/artifacts.py \
  src/rsi/budget.py \
  src/rsi/container_probe.py \
  src/rsi/container_solve.py \
  src/rsi/models.py \
  src/rsi/ports.py \
  /usr/local/lib/python3.12/site-packages/rsi/
COPY --chmod=0555 docker/solve_entrypoint.py /usr/local/bin/rsi-solve

LABEL org.opencontainers.image.title="Clean DGM v1 solve runtime" \
      org.opencontainers.image.description="Oracle-free isolated organism runtime" \
      rsi.image.role="solve"

ENV HOME=/tmp/home \
    LANG=C.UTF-8 \
    PATH=/usr/local/bin:/usr/bin:/bin \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    PYTHONNOUSERSITE=1

USER 65532:65532
WORKDIR /workspace
CMD ["/usr/local/bin/rsi-solve"]
