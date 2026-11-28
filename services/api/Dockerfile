# Build context: repo root  (docker build -f services/api/Dockerfile .)
FROM python:3.12-slim
WORKDIR /app
COPY runner /app/runner
COPY services/api /app/services/api
RUN pip install --no-cache-dir /app/runner "/app/services/api[postgres,k8s,hf]"
RUN useradd -u 1000 -m openlab && mkdir -p /data && chown openlab /data
USER 1000
ENV OPENLAB_DATA_DIR=/data
EXPOSE 8000
CMD ["uvicorn", "openlab_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
