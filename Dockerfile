FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    APP_MODE=api \
    LLM_PROVIDER=mock

WORKDIR /app

# build-essential/curl + libgomp1 (OpenMP usado por SHAP/modelos científicos) e git
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        git \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir jupyterlab notebook nbconvert ipykernel jupyter_http_over_ws

COPY . .

# Normaliza quebras de linha (evita erro CRLF entre Windows/Linux/macOS) e dá permissão
RUN sed -i 's/\r$//' scripts/docker_entrypoint.sh \
    && chmod +x scripts/docker_entrypoint.sh

EXPOSE 8000 8888

# Healthcheck adaptativo conforme o modo ativo (porta 8888 p/ Jupyter/Colab ou 8000 p/ API)
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD if [ "$APP_MODE" = "jupyter" ] || [ "$APP_MODE" = "colab" ]; then \
            curl -fsS "http://localhost:${JUPYTER_PORT:-8888}/api" >/dev/null || exit 1; \
        else \
            curl -fsS "http://localhost:${PORT:-8000}/health" >/dev/null || exit 1; \
        fi

ENTRYPOINT ["/app/scripts/docker_entrypoint.sh"]