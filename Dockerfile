FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY ui ./ui
COPY data ./data
RUN uv sync --no-dev
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "clinic_assistant.api:app", "--host", "0.0.0.0", "--port", "8000"]
