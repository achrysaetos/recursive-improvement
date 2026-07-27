# syntax=docker/dockerfile:1.7
ARG PYTHON_BASE
FROM --platform=linux/arm64 ${PYTHON_BASE}
ARG PYTHON_BASE

RUN case "${PYTHON_BASE}" in *@sha256:[0-9a-f][0-9a-f]*) ;; *) exit 64 ;; esac

RUN mkdir -p /opt/rsi /tmp/home \
    && chmod 0755 /opt/rsi /tmp/home

# Deliberately copy only the standalone entrypoint and driver. The score image
# contains no rsi package, corpus blueprints, oracle implementation, or outputs.
COPY --chmod=0555 src/rsi/container_score.py /usr/local/bin/rsi-score
COPY --chmod=0444 docker/injected_driver.py /opt/rsi/injected_driver.py

LABEL org.opencontainers.image.title="Clean DGM v1 score case" \
      org.opencontainers.image.description="Oracle-free one-case JSON driver" \
      rsi.image.role="score"

ENV HOME=/tmp/home \
    LANG=C.UTF-8 \
    PATH=/usr/local/bin:/usr/bin:/bin \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    PYTHONNOUSERSITE=1

USER 65532:65532
WORKDIR /workspace
CMD ["/usr/local/bin/rsi-score"]
