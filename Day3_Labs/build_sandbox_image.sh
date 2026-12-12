#!/usr/bin/env bash
# Build the sandbox image agent-tools:latest used by the OpenShell labs (Day 2, 3, 8).
#
#   bash build_sandbox_image.sh            # default: NO downloads - copies ~/labs/.venv + cached model (5-8 min)
#   bash build_sandbox_image.sh --online   # classic build: pip + Hugging Face download inside Docker
#
# Run from the Day 2 (or Day 3) folder. The default works even when pip inside Docker times out.
set -euo pipefail
cd "$(dirname "$0")"
IMG=agent-tools:latest

if [ "${1:-}" = "--online" ]; then
  docker build --network=host -t "$IMG" sandbox_image
  docker images agent-tools; exit 0
fi

SP="$HOME/labs/.venv/lib/python3.12/site-packages"
MODEL="$HOME/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5"
[ -d "$SP" ] || { echo "Missing $SP - run the VM setup first"; exit 1; }
docker image inspect python:3.12-slim >/dev/null 2>&1 || docker pull python:3.12-slim
if [ ! -d "$MODEL" ]; then
  echo "== Caching the embedding model on the VM"
  "$HOME/labs/.venv/bin/python" -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
fi

echo "== 1/3 Preparing build folder (copies ~/labs/.venv libraries, 1-2 min)"
TMP=$(mktemp -d); CTX="$TMP/ctx"
cp -r sandbox_image "$CTX"
mkdir -p "$CTX/hf_cache/hub"
cp -a "$SP" "$CTX/site-packages"
find "$CTX/site-packages" -name "__pycache__" -prune -exec rm -rf {} +
cp -rL "$MODEL" "$CTX/hf_cache/hub/"
du -sh "$CTX"

echo "== 2/3 Building $IMG (no pip / Hugging Face downloads)"
docker build -f "$CTX/Dockerfile.local" -t "$IMG" "$CTX"
rm -rf "$TMP"

echo "== 3/3 Testing the image"
docker run --rm "$IMG" python3 -c "import torch, faiss, sentence_transformers, langchain_core; print('IMAGE OK - torch', torch.__version__)"
docker run --rm "$IMG" whoami
docker images agent-tools
