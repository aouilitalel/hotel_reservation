FROM python:3.10-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

COPY src/ src/
COPY flows/ flows/
COPY tests/ tests/
COPY data/ data/

CMD ["bash", "-lc", "python -m flows.pipeline"]
