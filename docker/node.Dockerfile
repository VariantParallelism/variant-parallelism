# Runs a worker or a requester on an edge device. NumPy and LiteRT only; x86_64 and arm64.
FROM python:3.12-slim-bookworm
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE* ./
COPY src src
RUN pip install ".[worker]" \
    && python -c "import variant_parallelism.runtime.worker as w; w._interpreter_class()" \
    && useradd --create-home vp
USER vp
EXPOSE 7700
ENTRYPOINT ["vp"]
CMD ["worker"]
