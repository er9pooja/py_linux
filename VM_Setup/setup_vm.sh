#!/usr/bin/env bash
# One-time setup of a training VM (Ubuntu 22.04 / 24.04) for the AI Engineering & Agentic AI program.
# Run as a normal user with sudo:   bash setup_vm.sh
# Then log out and back in (docker group), and run:   bash verify_vm.sh
set -euo pipefail

LABS="$HOME/labs"
PY=python3.12

echo "== 1. Base packages"
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg git unzip jq build-essential software-properties-common redis-tools

echo "== 2. Python 3.12"
if ! command -v $PY >/dev/null; then                      # Ubuntu 22.04: add deadsnakes
  sudo add-apt-repository -y ppa:deadsnakes/ppa
  sudo apt-get update
fi
sudo apt-get install -y python3.12 python3.12-venv python3.12-dev

echo "== 3. Docker Engine (official repository)"
if ! command -v docker >/dev/null; then
  sudo install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
  sudo chmod a+r /etc/apt/keyrings/docker.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker

echo "== 4. Lab virtual environment ($LABS/.venv)"
mkdir -p "$LABS"
$PY -m venv "$LABS/.venv"
"$LABS/.venv/bin/pip" install --upgrade pip
"$LABS/.venv/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu      # CPU-only, small
"$LABS/.venv/bin/pip" install -r "$(dirname "$0")/requirements-lab.txt"

echo "== 5. Proxy virtual environment ($LABS/proxyenv) - separate on purpose"
$PY -m venv "$LABS/proxyenv"
"$LABS/proxyenv/bin/pip" install --upgrade pip
"$LABS/proxyenv/bin/pip" install -r "$(dirname "$0")/requirements-proxy.txt"

echo "== 6. Embedding model, downloaded once (BAAI/bge-small-en-v1.5)"
"$LABS/.venv/bin/python" -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5'); print('model cached')"

echo "== 7. Container images used by the labs"
sudo docker pull python:3.12-slim
sudo docker pull redis:7
sudo docker run -d --name redis --restart unless-stopped -p 6379:6379 redis:7 || true

echo "== 8. NVIDIA OpenShell CLI + local gateway"
curl -LsSf https://raw.githubusercontent.com/NVIDIA/OpenShell/main/install.sh | sh || \
  echo "!! OpenShell install failed - labs can use the commented Docker lines instead"
# Keep the OpenShell gateway running after logout/reboot (fixes "Connection refused")
sudo loginctl enable-linger "$USER"
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
systemctl --user daemon-reload 2>/dev/null || true
systemctl --user enable --now openshell-gateway 2>/dev/null || \
  systemctl --user enable --now snap.openshell.user-gateway.service 2>/dev/null || \
  echo "   (start the gateway after re-login: systemctl --user enable --now openshell-gateway)"

echo "== 8b. Sandbox image agent-tools:latest (has user 'sandbox', offline model cache)"
IMG_SRC=$(ls -d "$LABS"/Day2_Labs/sandbox_image "$LABS"/Day2_Labs/*/sandbox_image 2>/dev/null | head -1 || true)
if [ -n "$IMG_SRC" ] && [ -f "$(dirname "$IMG_SRC")/build_sandbox_image.sh" ]; then
  # copies ~/labs/.venv + cached model into the image: no pip downloads inside Docker
  sudo -E env HOME="$HOME" bash "$(dirname "$IMG_SRC")/build_sandbox_image.sh" \
    || echo "!! image build failed - later run: cd ~/labs/Day2_Labs && bash build_sandbox_image.sh"
else
  echo "   Day2_Labs not unzipped yet - later run: cd ~/labs/Day2_Labs && bash build_sandbox_image.sh"
fi

echo "== 9. .env template"
if [ ! -f "$LABS/.env" ]; then
cat > "$LABS/.env" <<'ENV'
AZURE_AI_ENDPOINT=https://<resource>.openai.azure.com/openai/v1/
AZURE_AI_API_KEY=<your key>
AZURE_AI_API_VERSION=2025-12-11
AZURE_AI_DEPLOYMENT=gpt-5.2-1
LITELLM_PROXY_URL=http://localhost:4000
LITELLM_MASTER_KEY=sk-train-1234
REDIS_URL=redis://localhost:6379/0
# Optional tracing (Day 3 Module 16, capstone):
# LANGFUSE_PUBLIC_KEY=pk-...
# LANGFUSE_SECRET_KEY=sk-...
# LANGFUSE_HOST=https://cloud.langfuse.com
ENV
  chmod 600 "$LABS/.env"
fi
echo "export PATH=\"\$HOME/.local/bin:\$PATH\"" >> "$HOME/.bashrc"

cat <<'DONE'

Setup finished.
  1. Log out and back in (so docker works without sudo).
  2. Put the real Azure values into ~/labs/.env and copy it into each day's folder.
  3. Copy the lab zips into ~/labs and unzip them.
  4. bash verify_vm.sh
DONE
