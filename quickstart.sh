#!/usr/bin/env bash
# Start the console on this machine: writes a private .env, builds, runs, waits.
#   ./quickstart.sh             Docker
#   ./quickstart.sh --env-only  only write .env (to run from source)
set -euo pipefail
cd "$(dirname "$0")"

rand() { od -An -N"$1" -tx1 /dev/urandom | tr -d ' \n'; }

if [ -f .env ]; then
  echo "Using the existing .env"
else
  umask 077
  cat > .env <<ENV
# Written by quickstart.sh. Never commit this file. All options: .env.example
FLASK_ENV=production
TRADING_MODE=paper
FLASK_SECRET_KEY=$(rand 32)
BROKER_ENCRYPTION_KEY=$(rand 32)
DEFAULT_ADMIN_USERNAME=admin
DEFAULT_ADMIN_PASSWORD=Jt!$(rand 9)A
# Plain HTTP on this machine only. Set to true behind HTTPS.
SESSION_COOKIE_SECURE=false
ENV
  echo "Wrote .env with random secrets"
fi
[ "${1:-}" = "--env-only" ] && exit 0

docker compose version >/dev/null 2>&1 || { echo "Docker with Compose is required: https://docs.docker.com/get-docker/"; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker is installed but not running. Start it and try again."; exit 1; }

mkdir -p backups
if [ "$(uname)" = Linux ] && [ "$(stat -c %u backups)" != 1000 ]; then
  echo "Note: daily backups need this once: sudo chown 1000:1000 backups"
fi

docker compose up -d --build
printf "Starting"
for _ in $(seq 1 60); do
  if curl -fsS http://localhost:5050/api/health 2>/dev/null | grep -q '"engine_running":true'; then
    echo
    echo "Ready: http://localhost:5050"
    echo "Sign in as admin. Password: grep DEFAULT_ADMIN_PASSWORD .env"
    echo "Stop:  docker compose down"
    exit 0
  fi
  printf "."; sleep 2
done
echo
echo "It did not become healthy. Logs: docker compose logs app"
exit 1
