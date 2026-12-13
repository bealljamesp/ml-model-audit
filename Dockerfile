# Reproducible environment for ml-model-audit.
# Build from the repo root:  docker build -t ml-model-audit .
# Run the tests:             docker run --rm ml-model-audit
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app/src
ENV OPENBLAS_CORETYPE=ARMV8

CMD ["pytest"]