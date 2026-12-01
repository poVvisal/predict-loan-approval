#!/usr/bin/env bash
# =============================================================================
# setup.sh - Bootstrap the Loan Approval FastAPI service on a fresh Linux VM
# Repo: https://github.com/poVvisal/predict-loan-approval
#
# Supported: Ubuntu 22.04 / 24.04 / 26.04, Debian 12+ (any apt-based VM:
#            AWS EC2, GCP, Azure, DigitalOcean, VirtualBox, ...)
#
# Usage (run as your normal user, NOT with sudo - the script calls sudo itself):
#
#   # Option A: one-liner on a brand-new VM
#   curl -fsSL https://raw.githubusercontent.com/poVvisal/predict-loan-approval/main/setup.sh | bash
#
#   # Option B: from an existing clone
#   git clone https://github.com/poVvisal/predict-loan-approval.git
#   cd predict-loan-approval && bash setup.sh
#
# Re-running is safe: it pulls the latest code and redeploys.
#
# Optional overrides (environment variables):
#   REPO_URL     git URL to clone      (default: this repo over HTTPS)
#   BRANCH       branch to deploy      (default: main)
#   INSTALL_DIR  where to clone        (default: ~/predict-loan-approval)
#   PORT         API port              (default: 8000)
# =============================================================================

set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/poVvisal/predict-loan-approval.git}"
BRANCH="${BRANCH:-main}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/predict-loan-approval}"
PORT="${PORT:-8000}"
SERVICE_NAME="loan-api"
FALLBACK_PYTHON="3.12"   # used only if the system python3 is not 3.11-3.13

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[WARN] %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[1;31m[ERROR] %s\033[0m\n' "$*" >&2; exit 1; }

# Python 3.11-3.13 is required: numpy 2.4 / scipy 1.16 need >= 3.11, and the
# pinned pandas 2.2.3 / scikit-learn 1.6.1 have no prebuilt wheels for 3.14+.
python_ok() {
  "$1" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null
}

apt_install() {
  sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a \
    apt-get install -y -q --no-install-recommends "$@"
}

main() {
  # ---------------------------------------------------------------- preflight
  log "[1/7] Pre-flight checks"
  if [[ $EUID -eq 0 && -n "${SUDO_USER:-}" ]]; then
    die "Don't run with sudo. Run as '${SUDO_USER}': bash setup.sh"
  fi
  if [[ $EUID -eq 0 ]] && ! command -v sudo >/dev/null 2>&1; then
    apt-get update -y -q && apt-get install -y -q sudo   # minimal root-only images
  fi
  command -v apt-get >/dev/null 2>&1 || die "This script supports apt-based distros (Ubuntu/Debian) only."
  command -v systemctl >/dev/null 2>&1 || die "systemd is required (the API runs as a systemd service)."
  # 'sudo -n true' uses passwordless sudo (EC2/cloud images) without prompting;
  # only fall back to a password prompt on VMs where the user actually has one.
  if ! sudo -n true 2>/dev/null; then
    echo "sudo needs your account password (cloud images like EC2 normally don't):"
    sudo -v || die "This user needs sudo rights."
  fi
  [[ -r /etc/os-release ]] && . /etc/os-release && echo "OS: ${PRETTY_NAME:-unknown} | user: $(whoami) | port: ${PORT}"

  # --------------------------------------------------------- system packages
  log "[2/7] Installing system packages (git, curl, python3-venv)"
  sudo env DEBIAN_FRONTEND=noninteractive apt-get update -y -q
  apt_install git curl ca-certificates python3 python3-venv python3-pip

  # ------------------------------------------------------------- get the code
  log "[3/7] Fetching source code"
  local script_dir=""
  if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  fi

  if [[ -n "$script_dir" && -f "$script_dir/deploy/deploy.sh" ]]; then
    REPO_DIR="$script_dir"                      # running from inside a clone
    echo "Using existing checkout: $REPO_DIR"
  else
    REPO_DIR="$INSTALL_DIR"                     # piped via curl | bash
    if [[ -d "$REPO_DIR/.git" ]]; then
      echo "Updating existing clone in $REPO_DIR"
    else
      echo "Cloning $REPO_URL ($BRANCH) -> $REPO_DIR"
      git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$REPO_DIR" \
        || die "git clone failed. If the repo is private, use REPO_URL=https://<TOKEN>@github.com/poVvisal/predict-loan-approval.git"
    fi
  fi

  if [[ -d "$REPO_DIR/.git" ]]; then
    git -C "$REPO_DIR" pull --ff-only origin "$BRANCH" \
      || warn "git pull failed (local changes?). Deploying the code currently on disk."
  fi

  local deploy_dir="$REPO_DIR/deploy"
  [[ -f "$deploy_dir/deploy.sh" ]]                || die "Missing $deploy_dir/deploy.sh"
  [[ -f "$deploy_dir/requirements.txt" ]]         || die "Missing $deploy_dir/requirements.txt"
  [[ -f "$deploy_dir/static/index.html" ]]        || die "Missing $deploy_dir/static/index.html (web app UI)"
  [[ -f "$REPO_DIR/model/loan_pipeline.joblib" ]] || die "Missing $REPO_DIR/model/loan_pipeline.joblib"

  # ------------------------------------------------------ python environment
  log "[4/7] Preparing Python virtual environment"
  local venv="$deploy_dir/.venv"
  if [[ -x "$venv/bin/python" ]] && ! python_ok "$venv/bin/python"; then
    echo "Existing venv uses an unsupported Python - recreating it."
    rm -rf "$venv"
  fi

  if python_ok python3; then
    echo "System $(python3 --version) is compatible."
  else
    warn "System $(python3 --version 2>&1) is not 3.11-3.13; provisioning Python ${FALLBACK_PYTHON} via uv."
    local uv_bin
    uv_bin="$(command -v uv || true)"
    if [[ -z "$uv_bin" ]]; then
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" INSTALLER_NO_MODIFY_PATH=1 sh
      uv_bin="$HOME/.local/bin/uv"
    fi
    if [[ ! -x "$venv/bin/python" ]]; then
      # --seed installs pip into the venv, which deploy.sh relies on
      "$uv_bin" venv --seed --python "$FALLBACK_PYTHON" "$venv"
    fi
  fi
  # (deploy.sh creates the venv with system python3 if it doesn't exist yet)

  # ------------------------------------------------------------- OS firewall
  log "[5/7] Opening port ${PORT}/tcp in the OS firewall (if ufw is active)"
  if command -v ufw >/dev/null 2>&1 && sudo ufw status 2>/dev/null | grep -q "Status: active"; then
    sudo ufw allow OpenSSH >/dev/null || true
    sudo ufw allow "${PORT}/tcp"
  else
    echo "ufw not active - nothing to do."
  fi

  # ------------------------------------------------------------------ deploy
  log "[6/7] Running deploy/deploy.sh (swap, pip install, systemd service)"
  chmod +x "$deploy_dir/deploy.sh"
  # </dev/null so deploy.sh can't swallow the rest of a piped (curl | bash) script
  PORT="$PORT" bash "$deploy_dir/deploy.sh" </dev/null

  # ----------------------------------------------------------------- summary
  log "[7/7] Done"
  local public_ip local_ip
  public_ip="$(curl -fsS --max-time 3 https://api.ipify.org 2>/dev/null || true)"
  local_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
  cat <<EOF

============================================================
 Loan Approval Web App & API is running as '${SERVICE_NAME}'
 Code dir     : ${REPO_DIR}
 Local Web UI : http://${local_ip:-127.0.0.1}:${PORT}/
 Public Web UI: http://${public_ip:-<VM_PUBLIC_IP>}:${PORT}/
 Swagger Docs : http://${public_ip:-<VM_PUBLIC_IP>}:${PORT}/docs
 Health Check : http://${public_ip:-<VM_PUBLIC_IP>}:${PORT}/health

 Status       : sudo systemctl status ${SERVICE_NAME} --no-pager
 Logs         : sudo journalctl -u ${SERVICE_NAME} -f
 Redeploy     : bash ${REPO_DIR}/setup.sh

 NOTE: also allow inbound TCP ${PORT} in your cloud firewall /
       security group (AWS SG, GCP VPC firewall, Azure NSG, ...).
============================================================
EOF
}

# Wrapped in main() so a partially downloaded script (curl | bash) never runs half-way.
main "$@"
