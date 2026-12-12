FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY vectorforge ./vectorforge
COPY eval ./eval
RUN pip install --no-cache-dir '.[ann]' && useradd --create-home app && mkdir /data && chown app /data
COPY benchmarks ./benchmarks
USER app
ENV VECTORFORGE_DATA=/data
EXPOSE 8000
CMD ["uvicorn", "vectorforge.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
