# Built and run on x86_64 Linux against PostgreSQL 17, with made-up passages and the offline stub; not with the real corpus.
FROM python:3.12-slim

RUN pip install --no-cache-dir uv==0.13.7
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra api --extra embed --extra llm

ENV PATH="/app/.venv/bin:$PATH" HF_HOME=/hf
EXPOSE 8000
# Offline stub LLM by default; see the README for the provider mode (paid, capped).
CMD ["ragbench", "serve", "--host", "0.0.0.0", "--port", "8000"]
