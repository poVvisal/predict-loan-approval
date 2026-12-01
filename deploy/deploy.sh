#!/usr/bin/env bash
# One-command idempotent deploy script for Ubuntu 24.04 / 22.04 AWS Free Tier EC2
# Usage:
#   chmod +x deploy.sh
#   ./deploy.sh

set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_NAME="loan-api"
PORT="${PORT:-8000}"
RUN_USER="${SUDO_USER:-$(whoami)}"

echo "=== [1/6] Checking model artifacts & static web UI ==="
if [[ -f "$APP_DIR/model/loan_pipeline.joblib" ]]; then
  MODEL_DIR="$APP_DIR/model"
elif [[ -f "$APP_DIR/../model/loan_pipeline.joblib" ]]; then
  MODEL_DIR="$(cd "$APP_DIR/../model" && pwd)"
else
  echo "[ERROR] loan_pipeline.joblib not found in $APP_DIR/model or $APP_DIR/../model"
  exit 1
fi
echo "Using MODEL_DIR=$MODEL_DIR"

MODEL_COUNT=1
for base_model in random_forest_pipeline.joblib gradient_boosting_pipeline.joblib decision_tree_pipeline.joblib; do
  if [[ -f "$MODEL_DIR/$base_model" ]]; then
    MODEL_COUNT=$((MODEL_COUNT + 1))
  else
    echo "[WARN] Optional base model missing: $MODEL_DIR/$base_model"
  fi
done
echo "Found ${MODEL_COUNT}/4 .joblib pipelines in $MODEL_DIR"

if [[ -f "$APP_DIR/static/index.html" ]]; then
  echo "Found editorial web UI: $APP_DIR/static/index.html"
else
  echo "[WARN] Static web UI not found at $APP_DIR/static/index.html (GET / will redirect to /docs)"
fi

echo "=== [2/6] Ensuring 1 GB swap on 1 GiB RAM Free Tier EC2 ==="
TOTAL_MEM_MB=$(awk '/MemTotal/ {printf "%d", $2/1024}' /proc/meminfo)
if [[ "$TOTAL_MEM_MB" -lt 1500 ]] && ! swapon --show | grep -q '/swapfile'; then
  if [[ ! -f /swapfile ]]; then
    echo "Creating 1 GB /swapfile to prevent pip OOM on ${TOTAL_MEM_MB} MB RAM instance..."
    sudo fallocate -l 1G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=1024
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
  fi
  sudo swapon /swapfile
  if ! grep -q '^/swapfile ' /etc/fstab; then
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  fi
  echo "Swap enabled."
else
  echo "Memory (${TOTAL_MEM_MB} MB) / swap already sufficient."
fi

echo "=== [3/6] Installing Python venv & curl if needed ==="
if ! python3 -m venv --help >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y python3-venv python3-pip curl
fi

echo "=== [4/6] Setting up Python virtual environment & pinned packages ==="
cd "$APP_DIR"
if [[ ! -d "$APP_DIR/.venv" ]]; then
  python3 -m venv "$APP_DIR/.venv"
fi
"$APP_DIR/.venv/bin/pip" install --upgrade pip --no-cache-dir
"$APP_DIR/.venv/bin/pip" install --no-cache-dir -r "$APP_DIR/requirements.txt"

echo "=== [5/6] Configuring systemd service ($SERVICE_NAME on port $PORT, 1 worker) ==="
sudo tee "/etc/systemd/system/${SERVICE_NAME}.service" >/dev/null <<EOF
[Unit]
Description=Loan Approval Prediction FastAPI Service
After=network.target

[Service]
Type=simple
User=${RUN_USER}
WorkingDirectory=${APP_DIR}
Environment=MODEL_DIR=${MODEL_DIR}
Environment=PYTHONUNBUFFERED=1
ExecStart=${APP_DIR}/.venv/bin/uvicorn app:app --host 0.0.0.0 --port ${PORT} --workers 1
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}"
sudo systemctl restart "${SERVICE_NAME}"

echo "=== [6/6] Verifying local /health and / (Web UI) endpoints ==="
for i in {1..15}; do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo ""
    curl -s "http://127.0.0.1:${PORT}/health"
    echo ""
    break
  fi
  sleep 1
done

if ! curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[ERROR] Service failed to start. Recent logs:"
  sudo journalctl -u "${SERVICE_NAME}" -n 30 --no-pager
  exit 1
fi

if [[ -f "$APP_DIR/static/index.html" ]]; then
  if curl -fsS "http://127.0.0.1:${PORT}/" | grep -q "Who Gets the Loan"; then
    echo "Web UI verified at http://127.0.0.1:${PORT}/"
  else
    echo "[WARN] GET / did not return expected Web UI markup."
  fi
fi

# Fetch public IPv4 via IMDSv2 (safe fallback if IMDS unavailable)
TOKEN=$(curl -fsS --connect-timeout 1 --max-time 2 -X PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null || true)
PUBLIC_IP=$(curl -fsS --connect-timeout 1 --max-time 2 -H "X-aws-ec2-metadata-token: ${TOKEN}" "http://169.254.169.254/latest/meta-data/public-ipv4" 2>/dev/null || true)
PUBLIC_IP="${PUBLIC_IP:-<YOUR_EC2_PUBLIC_IP>}"

echo ""
echo "============================================================"
echo " Deployment complete!"
echo " Service status : sudo systemctl status ${SERVICE_NAME}"
echo " Live logs      : sudo journalctl -u ${SERVICE_NAME} -f"
echo " Web App UI     : http://${PUBLIC_IP}:${PORT}/"
echo " Health URL     : http://${PUBLIC_IP}:${PORT}/health"
echo " Swagger Docs   : http://${PUBLIC_IP}:${PORT}/docs"
echo " Committee API  : http://${PUBLIC_IP}:${PORT}/predict/committee"
echo " Predict API    : http://${PUBLIC_IP}:${PORT}/predict"
echo "============================================================"
