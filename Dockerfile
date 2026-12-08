# Build sourceless first-party bytecode with the exact same Python release used
# by the runtime. Installing dependencies in a separate stage keeps build tools
# and project .py files out of the final image.
FROM python:3.13-slim AS dependencies
WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir --prefix=/install -r /tmp/requirements.txt

FROM python:3.13-slim AS bytecode
WORKDIR /app
COPY --from=dependencies /install /install
ENV PYTHONPATH=/app:/install/lib/python3.13/site-packages
COPY recsys_vnpt/ /app/recsys_vnpt/
COPY rule_info.parquet /app/rule_info.parquet
RUN python -m compileall -b -q /app/recsys_vnpt \
    && find /app/recsys_vnpt -type f -name '*.py' -delete \
    && find /app/recsys_vnpt -type d -name '__pycache__' -prune -exec rm -rf {} + \
    && mkdir -p /app/config

FROM python:3.13-slim AS runtime
WORKDIR /app
ENV PATH=/install/bin:$PATH \
    PYTHONPATH=/app:/install/lib/python3.13/site-packages \
    CUDA_PATH=/install/lib/python3.13/site-packages/nvidia/cu13 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
COPY --from=dependencies /install /install
COPY --from=bytecode /app/recsys_vnpt/ /app/recsys_vnpt/
COPY --from=bytecode /app/rule_info.parquet /app/rule_info.parquet
RUN mkdir -p /app/config
ENTRYPOINT ["python", "-m", "recsys_vnpt.docker_cli"]
