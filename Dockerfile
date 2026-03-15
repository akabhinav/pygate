FROM python:3.12-slim AS base
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev && rm -rf /var/lib/apt/lists/*

FROM base AS deps
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[all]"

FROM deps AS runtime
# Non-root user for security
RUN addgroup --system pygate && adduser --system --ingroup pygate pygate
COPY --chown=pygate:pygate . .
USER pygate

EXPOSE 4000
CMD ["gunicorn", "pygate.main:app", \
     "-w", "4", \
     "-k", "uvicorn.workers.UvicornWorker", \
     "--bind", "0.0.0.0:4000", \
     "--timeout", "600", \
     "--graceful-timeout", "30", \
     "--max-requests", "10000", \
     "--max-requests-jitter", "1000"]
