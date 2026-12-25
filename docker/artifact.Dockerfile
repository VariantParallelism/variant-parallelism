# Training, evaluation and figures of both papers. x86_64; needs the NVIDIA Container Toolkit.
# CUDA comes from the pip packages in requirements-lock.txt, so no CUDA base image is needed.
FROM python:3.12-slim-bookworm
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/mpl \
    KERAS_HOME=/data/keras VP_DATA=/data VP_RUNS=/runs
WORKDIR /app
COPY requirements-lock.txt .
RUN pip install -r requirements-lock.txt
COPY pyproject.toml README.md LICENSE* CITATION.cff reproduce.sh ./
COPY src src
COPY configs configs
COPY scripts scripts
COPY results results
COPY tests tests
RUN pip install --no-deps -e . \
    && python -c "import tensorflow, variant_parallelism.figures" \
    && mkdir -p /data /runs /tmp/mpl && chmod -R a+rwX /data /runs /tmp/mpl
VOLUME ["/data", "/runs"]
ENTRYPOINT ["./reproduce.sh"]
CMD ["--help"]
