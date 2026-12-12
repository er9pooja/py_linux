# Training VM setup (Ubuntu 22.04 / 24.04)

**Easiest:** put all zips in your home folder and run `bash easy_setup.sh` (asks for Azure settings, installs, unpacks, verifies).

**Or step by step** (once per VM, or on a golden image):
```
bash setup_vm.sh            # ~15-25 min, mostly downloads
# log out and back in (docker group)
nano ~/labs/.env            # real Azure values
bash verify_vm.sh           # every line must say OK
```

## What gets installed

| Component | Version / source | Used on |
|---|---|---|
| Base tools: git, curl, jq, build-essential, redis-tools | apt | all days |
| Python 3.12 + venv | apt (deadsnakes PPA on 22.04) | all days |
| Docker Engine + buildx + compose | download.docker.com | Days 2-4, 7-8 (OpenShell needs Docker 28.04+) |
| Lab venv `~/labs/.venv` | requirements-lab.txt (pinned, tested set) + CPU PyTorch | Days 1-8 |
| Proxy venv `~/labs/proxyenv` | requirements-proxy.txt (LiteLLM 1.112.2) | Days 6-8 |
| Embedding model `BAAI/bge-small-en-v1.5` | Hugging Face, cached | Days 1-8 |
| Container images `python:3.12-slim`, `redis:7` | Docker Hub | Days 2-4, 7-8 |
| Redis container on :6379 (auto-restart) | docker | Days 3, 7-8 |
| NVIDIA OpenShell CLI + local gateway | official install script | Days 2-4, capstone |
| `~/labs/.env` template | created, mode 600 | all days |

**Built during the course, not by this script:** the `agent-tools:latest` sandbox image, built by `setup_vm.sh` (or later: `cd ~/labs/Day2_Labs && bash build_sandbox_image.sh`). Pre-build it on the golden image if you want to save class time.

**Optional:**
- Langfuse for Module 16 tracing: use Langfuse Cloud keys in `.env`, or self-host it with Docker Compose by following the Langfuse docs.
- VS Code on the participant's laptop, with the Remote-SSH extension, connected to this VM.

## VM size per participant
4 vCPU (8 for Days 7-8 load tests), 16 GB RAM, 60 GB disk, no GPU.

Outbound access needed to:
- your Azure OpenAI endpoint;
- pypi.org and files.pythonhosted.org;
- download.pytorch.org;
- huggingface.co;
- github.com and raw.githubusercontent.com;
- ghcr.io, registry-1.docker.io and download.docker.com.

## Port map (all on localhost)
| Port | Service |
|---|---|
| 4000 | LiteLLM proxy |
| 6379 | Redis |
| 8000 | Docs MCP server (HTTP mode) |
| 8700 | Control plane + dashboard |
