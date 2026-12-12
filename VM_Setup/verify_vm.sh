#!/usr/bin/env bash
# Check a training VM after setup_vm.sh. Every line should say OK before Day 1.
LABS="$HOME/labs"
PY="$LABS/.venv/bin/python"
pass=0; fail=0
ok()   { echo "  OK    $1"; pass=$((pass+1)); }
bad()  { echo "  FAIL  $1   -> $2"; fail=$((fail+1)); }
check() { if eval "$2" >/dev/null 2>&1; then ok "$1"; else bad "$1" "$3"; fi; }

echo "Training VM check"
check "Ubuntu + kernel 6.x (Landlock)" "uname -r | grep -qE '^(6|7)\\.'"            "older kernel: OpenShell filesystem rules run best-effort"
check "Python 3.12 lab venv"           "$PY -c 'import sys; assert sys.version_info[:2]==(3,12)'" "re-run setup_vm.sh step 4"
check "Lab packages import"            "$PY -c 'import openai, langchain, langgraph, crewai, mcp, faiss, sentence_transformers, networkx, fastapi, redis, langfuse'" "pip install -r requirements-lab.txt"
check "mcp pinned to 1.30.x"           "$PY -c 'import importlib.metadata as m; assert m.version(\"mcp\").startswith(\"1.30\")'" "pip install mcp==1.30.0"
check "Embedding model cached"         "HF_HUB_OFFLINE=1 $PY -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')\"" "re-run setup_vm.sh step 6"
check "Proxy venv: litellm"            "$LABS/proxyenv/bin/litellm --version"         "pip install 'litellm[proxy]' in proxyenv"
check "Docker without sudo"            "docker info"                                   "log out/in, or: sudo usermod -aG docker \$USER"
check "Docker can run containers"      "docker run --rm python:3.12-slim python -c 'print(1)'" "check the Docker daemon"
check "Redis reachable"                "redis-cli -h localhost ping | grep -q PONG"   "docker start redis"
check "OpenShell CLI + gateway"        "openshell status"                              "re-run the OpenShell installer, or use the Docker lines"
check "Sandbox image agent-tools"       "docker image inspect agent-tools:latest"        "cd ~/labs/Day2_Labs && bash build_sandbox_image.sh"
check "OpenShell sandbox runs"         "openshell sandbox create --no-keep --from docker.io/library/python:3.12-slim -- python3 -c \"print('sandbox ok')\"" "see OpenShell docs; Docker fallback available"
check ".env present"                   "test -f $LABS/.env && ! grep -q '<your key>' $LABS/.env" "fill in ~/labs/.env"
if [ -f "$LABS/.env" ] && ! grep -q '<your key>' "$LABS/.env"; then
  check "Azure model answers"          "cd $LABS && $PY -c \"
import os; from dotenv import load_dotenv; from openai import OpenAI
load_dotenv(); c=OpenAI(base_url=os.environ['AZURE_AI_ENDPOINT'], api_key=os.environ['AZURE_AI_API_KEY'])
r=c.chat.completions.create(model=os.environ['AZURE_AI_DEPLOYMENT'], messages=[{'role':'user','content':'Say ok'}])
assert r.choices[0].message.content\"" "check endpoint (must end in /openai/v1/), key and deployment name"
fi
echo
echo "$pass OK, $fail FAIL"
