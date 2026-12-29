#!/usr/bin/env sh
set -e

# Se o usuário passar um comando explícito (ex.: pytest, bash, python ...), executa direto.
if [ "$#" -gt 0 ]; then
    exec "$@"
fi

MODE="${APP_MODE:-api}"

case "$MODE" in
    api)
        exec uvicorn src.api.app:app --host 0.0.0.0 --port "${PORT:-8000}"
        ;;
    jupyter)
        exec jupyter lab \
            --ip=0.0.0.0 \
            --port="${JUPYTER_PORT:-8888}" \
            --no-browser \
            --allow-root \
            --ServerApp.allow_origin='*' \
            --IdentityProvider.token="${JUPYTER_TOKEN:-}"
        ;;
    colab)
        # Google Colab "Local Runtime": exige jupyter server + extensão
        # jupyter_http_over_ws e allow_origin do Colab, com port_retries=0.
        jupyter server extension enable --py jupyter_http_over_ws >/dev/null 2>&1 || true
        exec jupyter server \
            --ip=0.0.0.0 \
            --port="${JUPYTER_PORT:-8888}" \
            --no-browser \
            --allow-root \
            --ServerApp.allow_origin='https://colab.research.google.com' \
            --ServerApp.port_retries=0 \
            --ServerApp.allow_credentials=True \
            --IdentityProvider.token="${JUPYTER_TOKEN:-fiap}"
        ;;
    *)
        echo "APP_MODE inválido: $MODE (use: api | jupyter | colab)" >&2
        exit 1
        ;;
esac
