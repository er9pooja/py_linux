# Sandbox image for Module 12: the agent's tools, Python packages, embedding model
# and FAISS index are all baked in, so tools run with NO network access at run time.
#
# Build:   docker build --network=host -t agent-tools:latest sandbox_image
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    HF_HOME=/opt/agent/hf_cache

# ps/pkill for state snapshots (Module 15)
RUN apt-get update && apt-get install -y --no-install-recommends procps && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch keeps the image much smaller than the default CUDA build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install faiss-cpu sentence-transformers langchain-core langchain-community \
                langchain-huggingface langchain-text-splitters mcp

# Non-root user and a writable workspace (matches the OpenShell policy)
RUN useradd --create-home --uid 10001 sandbox && \
    mkdir -p /sandbox && chown sandbox:sandbox /sandbox

WORKDIR /opt/agent
COPY tool_runner.py .

# Download the embedding model and build the index at BUILD time (network allowed here)
RUN python3 tool_runner.py --build-index && chmod -R a+rX /opt/agent

# At RUN time: offline, non-root, read-only code and model, write only to /sandbox and /tmp
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HOME=/sandbox \
    XDG_CACHE_HOME=/tmp/cache
USER sandbox
WORKDIR /sandbox
CMD ["sleep", "infinity"]
