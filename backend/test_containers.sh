#!/usr/bin/env bash
# Exercise the current checkout in disposable containers with no published ports.
# Run after building the Compose backend image.
set -euo pipefail
cd "$(dirname "$0")"
image="${BACKEND_IMAGE:-data-scientist-backend:latest}"
name="ds-audit-$(openssl rand -hex 8)"
password="$(openssl rand -hex 24)"
docker network create --internal "$name" >/dev/null
cleanup() {
    docker rm -fv "$name-api" "$name-db" "$name-redis" >/dev/null 2>&1 || true
    docker network rm "$name" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker run --rm -d --network "$name" --network-alias pg --name "$name-db" \
    -e POSTGRES_PASSWORD="$password" -e POSTGRES_DB=qa pgvector/pgvector:pg16 >/dev/null
docker run --rm -d --network "$name" --network-alias redis --name "$name-redis" redis:7-alpine >/dev/null
for i in {1..30}; do
    if docker exec "$name-db" pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; then break; fi
    sleep 1
done
docker exec "$name-db" pg_isready -h 127.0.0.1 -U postgres

docker run --rm -i --network "$name" --workdir /tmp --name "$name-api" \
    -e DATABASE_URL="postgresql+asyncpg://postgres:$password@pg:5432/qa" \
    -e DATABASE_URL_SYNC="postgresql://postgres:$password@pg:5432/qa" \
    -e REDIS_URL=redis://redis:6379/0 -e USE_CELERY=true -e LLM_PROVIDER=disabled \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/qa -e SECRET_KEY="$(openssl rand -hex 32)" \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e LOKY_MAX_CPU_COUNT=2 \
    -v "$PWD/app:/qa/app:ro" -v "$PWD/test_lifecycle.py:/qa/test_lifecycle.py:ro" \
    "$image" python - <<'PY'
import subprocess
import sys
from app.workers.celery_app import celery_app
from test_lifecycle import exercise

worker = subprocess.Popen([sys.executable, "-c", """
from app.ml.recommendation import ALGORITHM_REGISTRY
from app.workers.celery_app import celery_app
for name in list(ALGORITHM_REGISTRY):
    if name not in {"knn", "decision_tree"}:
        del ALGORITHM_REGISTRY[name]
celery_app.worker_main(["worker", "--pool=solo", "--loglevel=INFO"])
"""])
try:
    for _ in range(12):
        if worker.poll() is not None:
            raise RuntimeError("The isolated worker exited before startup")
        if celery_app.control.inspect(timeout=1).ping():
            break
    else:
        raise RuntimeError("The isolated Celery worker did not respond")
    exercise()
    stats = celery_app.control.inspect(timeout=3).stats()
    assert any(s["total"].get("train_models", 0) for s in stats.values()), stats
    print("PostgreSQL and Celery lifecycle passed")
finally:
    worker.terminate()
    worker.wait(timeout=20)
PY
