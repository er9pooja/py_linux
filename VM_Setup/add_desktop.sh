#!/usr/bin/env bash
# Add a light Linux desktop (XFCE) + RDP + VS Code to an Azure Ubuntu VM.
# Run on the VM:  bash add_desktop.sh      (takes ~10 minutes)
set -e

echo "== 1. Desktop (XFCE) + RDP server =="
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y xfce4 xfce4-goodies xrdp dbus-x11
sudo adduser xrdp ssl-cert                        # lets xrdp read its TLS key
echo "xfce4-session" > ~/.xsession                 # RDP opens XFCE, not a blank screen
sudo systemctl enable --now xrdp

echo "== 2. VS Code + Firefox inside the VM =="
wget -qO /tmp/code.deb "https://code.visualstudio.com/sha/download?build=stable&os=linux-deb-x64"
sudo apt-get install -y /tmp/code.deb
sudo snap install firefox || true

echo "== 3. Password for RDP login (SSH keys don't work for RDP) =="
sudo passwd "$USER"

echo
echo "Done. Connect with RDP to port 3389 as user: $USER"
echo "Tip: log out of any other desktop session first, or RDP shows a black screen."
