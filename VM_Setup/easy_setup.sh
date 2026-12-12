#!/usr/bin/env bash
# ONE command for the whole VM setup. Keep the course files in ANY folder, e.g. ~/lab:
#     cd ~/lab && bash VM_Setup/easy_setup.sh            (or: bash VM_Setup/easy_setup.sh ~/lab)
# It looks for Day*_Labs zips OR unzipped Day*_Labs folders (git clone) in that folder,
# asks for your Azure settings, installs everything into ~/labs and checks the VM.
set -euo pipefail
SETUP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"       # where this script lives
SRC="$(cd "${1:-$PWD}" && pwd)"                                  # where the course files are
echo "Course files folder: $SRC"

echo "=== Azure OpenAI settings (asked once, saved to ~/labs/.env) ==="
read -rp  "Endpoint (https://<resource>.openai.azure.com/openai/v1/): " EP
read -rsp "API key (hidden): " KEY; echo
read -rp  "Deployment name [gpt-5.2-1]: " DEP; DEP=${DEP:-gpt-5.2-1}
case "$EP" in */openai/v1/) ;; */openai/v1) EP="$EP/" ;; *) EP="${EP%/}/openai/v1/" ;; esac

mkdir -p "$HOME/labs"
cat > "$HOME/labs/.env" <<ENV
AZURE_AI_ENDPOINT=$EP
AZURE_AI_API_KEY=$KEY
AZURE_AI_API_VERSION=2025-12-11
AZURE_AI_DEPLOYMENT=$DEP
LITELLM_PROXY_URL=http://localhost:4000
LITELLM_MASTER_KEY=sk-train-1234
REDIS_URL=redis://localhost:6379/0
ENV
chmod 600 "$HOME/labs/.env"

echo "=== Unpacking zips ==="
sudo apt-get update -qq && sudo apt-get install -y -qq unzip >/dev/null
shopt -s nullglob
for z in "$SRC"/Day*_Labs.zip "$SRC"/Capstone_Solution.zip "$SRC"/Assignments_Learner.zip; do
  [ -f "$z" ] || continue
  unzip -oq "$z" -d "$HOME/labs" && echo "  unzipped $(basename "$z")"
done
for d in "$SRC"/Day*_Labs "$SRC"/Assignments "$SRC"/Capstone_Solution; do      # folders from git clone
  [ -d "$d" ] && [ "$(cd "$d" && pwd)" != "$HOME/labs/$(basename "$d")" ] && \
    cp -r "$d" "$HOME/labs/" && echo "  copied $(basename "$d")"
done
shopt -u nullglob

echo "=== Installing everything (15-25 min, mostly downloads) ==="
bash "$SETUP_DIR/setup_vm.sh"

for d in "$HOME"/labs/Day*_Labs "$HOME"/labs/Day*_Labs/Day*_Labs "$HOME"/labs/Capstone_Solution "$HOME"/labs/Assignments/Day*; do
  [ -d "$d" ] && cp "$HOME/labs/.env" "$d/"
done
for m in "$HOME"/labs/Day3_Labs/milestone "$HOME"/labs/Day3_Labs/Day3_Labs/milestone; do
  [ -d "$m" ] && cp "$HOME/labs/.env" "$m/"
done

echo "=== Checking the VM ==="
sg docker -c "bash $SETUP_DIR/verify_vm.sh"     # docker group works without reconnecting

cat <<'DONE'

All done. To start a lab:
    cd ~/labs/Day1_Labs && source ~/labs/.venv/bin/activate && python module1_first_call.py
In VS Code: F1 -> "Python: Select Interpreter" -> ~/labs/.venv/bin/python
(Close and reopen the remote connection once, so docker works in new terminals too.)
DONE
