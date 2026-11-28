# Training image: Axolotl (TRL + PEFT + DeepSpeed/FSDP + bitsandbytes) + the OpenLab runner entrypoint.
# Build context: repo root.  PIN THE BASE BY DIGEST before production use so re-runs are reproducible.
ARG AXOLOTL_BASE=axolotlai/axolotl:main-latest
FROM ${AXOLOTL_BASE}
COPY runner /opt/openlab/runner
RUN pip install --no-cache-dir /opt/openlab/runner
ENV OPENLAB_RUNNER_MODE=real HF_HUB_OFFLINE=1
# Weights are mirrored into platform storage at import time; jobs never download from the internet.
USER 1000
ENTRYPOINT ["python", "-m", "openlab_runner.main"]
