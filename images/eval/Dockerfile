# Eval image: lm-evaluation-harness with the vLLM backend + the OpenLab runner entrypoint.
# Build context: repo root.  PIN THE BASE BY DIGEST before production use.
ARG VLLM_BASE=vllm/vllm-openai:latest
FROM ${VLLM_BASE}
RUN pip install --no-cache-dir "lm_eval[vllm]"
COPY runner /opt/openlab/runner
RUN pip install --no-cache-dir /opt/openlab/runner
ENV OPENLAB_RUNNER_MODE=real HF_HUB_OFFLINE=1
USER 1000
ENTRYPOINT ["python", "-m", "openlab_runner.main"]
