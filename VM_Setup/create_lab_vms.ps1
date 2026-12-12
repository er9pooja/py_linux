<#
  Create N Ubuntu 24.04 desktop VMs (XFCE + remote desktop + VS Code + Firefox) for the Agentic AI labs.

  Needs: Azure CLI (https://aka.ms/installazurecliwindows), then once:  az login
  Run in PowerShell:
      Set-ExecutionPolicy -Scope Process Bypass
      .\create_lab_vms.ps1                                   # 5 VMs, RDP open to YOUR IP only
      .\create_lab_vms.ps1 -Count 3 -AllowedIps "49.36.237.48,103.21.10.0/24"
  Output: vm_logins.csv  (name, public IP, user, password)  - keep it private.
  Delete everything after the course:  az group delete -n rg-agentic-class --yes --no-wait
#>
param(
  [int]    $Count        = 5,
  [string] $ResourceGroup = "rg-agentic-class",
  [string] $Location     = "centralindia",
  [string] $Prefix       = "agentic-vm",
  [string] $Size         = "Standard_D4s_v5",     # 4 vCPU, 16 GB per VM
  [string] $AdminUser    = "azureuser",
  [string] $AllowedIps   = ""                      # who may connect with remote desktop; default = this PC's public IP
)
$ErrorActionPreference = "Stop"

function New-LabPassword {
  $sets = @('ABCDEFGHJKLMNPQRSTUVWXYZ', 'abcdefghijkmnpqrstuvwxyz', '23456789', '!@#%*')
  $pw = foreach ($s in $sets) { $s[(Get-Random -Maximum $s.Length)] }          # one of each kind
  $all = -join $sets
  $pw += 1..12 | ForEach-Object { $all[(Get-Random -Maximum $all.Length)] }
  -join ($pw | Sort-Object { Get-Random })
}

# ---------- checks ----------
az account show --query name -o tsv | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Run 'az login' first." }
if (-not $AllowedIps) { $AllowedIps = (Invoke-RestMethod -Uri "https://api.ipify.org").Trim() }
Write-Host "Subscription : $(az account show --query name -o tsv)"
Write-Host "Creating     : $Count x $Size in $Location, resource group $ResourceGroup"
Write-Host "RDP allowed  : $AllowedIps"
Write-Host "vCPUs needed : $($Count * 4)  (check: az vm list-usage -l $Location -o table | findstr /i DSv5)`n"

# ---------- first-boot script: desktop, remote desktop, VS Code, Firefox ----------
$cloudInit = @"
#cloud-config
package_update: true
packages: [xfce4, xfce4-goodies, xrdp, dbus-x11, unzip, wget, git, curl]
runcmd:
  - adduser xrdp ssl-cert
  - echo xfce4-session > /home/$AdminUser/.xsession
  - chown ${AdminUser}:${AdminUser} /home/$AdminUser/.xsession
  - systemctl enable --now xrdp
  - wget -qO /tmp/code.deb "https://code.visualstudio.com/sha/download?build=stable&os=linux-deb-x64"
  - DEBIAN_FRONTEND=noninteractive apt-get install -y /tmp/code.deb
  - snap install firefox || true
  - echo "desktop ready" > /var/log/lab-desktop-ready
"@
$ciFile = Join-Path $env:TEMP "lab-cloud-init.yaml"
Set-Content -Path $ciFile -Value $cloudInit -Encoding ascii

az group create -n $ResourceGroup -l $Location -o none
az network vnet create -g $ResourceGroup -n lab-vnet --address-prefixes 10.20.0.0/16 `
  --subnet-name lab-subnet --subnet-prefixes 10.20.1.0/24 -o none      # one shared network for all VMs

# ---------- create all VMs in parallel ----------
$logins = @()
for ($i = 1; $i -le $Count; $i++) {
  $name = "{0}-{1:D2}" -f $Prefix, $i
  $pw = New-LabPassword
  Write-Host "Starting $name ..."
  az vm create -g $ResourceGroup -n $name `
    --image "Canonical:ubuntu-24_04-lts:server:latest" --size $Size `
    --admin-username $AdminUser --admin-password $pw --authentication-type password `
    --os-disk-size-gb 128 --storage-sku Premium_LRS --public-ip-sku Standard `
    --vnet-name lab-vnet --subnet lab-subnet `
    --nsg-rule NONE --custom-data $ciFile --no-wait -o none
  $logins += [pscustomobject]@{ Name = $name; PublicIP = ""; User = $AdminUser; Password = $pw }
}

# ---------- wait, open RDP for the allowed IPs only, collect IPs ----------
foreach ($vm in $logins) {
  Write-Host "Waiting for $($vm.Name) ..."
  az vm wait -g $ResourceGroup -n $vm.Name --created --timeout 1800 -o none
  if ($LASTEXITCODE -ne 0) { Write-Warning "$($vm.Name) was not created (quota?). See: az vm list -g $ResourceGroup -o table"; continue }
  az network nsg rule create -g $ResourceGroup --nsg-name "$($vm.Name)NSG" -n RDP-allowed `
    --priority 310 --protocol Tcp --destination-port-ranges 3389 `
    --source-address-prefixes ($AllowedIps -split ",") --access Allow -o none
  $vm.PublicIP = az vm show -d -g $ResourceGroup -n $vm.Name --query publicIps -o tsv
}

$logins | Export-Csv -Path "vm_logins.csv" -NoTypeInformation
$logins | Format-Table Name, PublicIP, User, Password -AutoSize
Write-Host "Saved vm_logins.csv"
Write-Host "The desktop installs in the background: wait 15 minutes, then connect with mstsc to each PublicIP."
Write-Host "Check one VM:  az vm run-command invoke -g $ResourceGroup -n $($logins[0].Name) --command-id RunShellScript --scripts 'cloud-init status --wait; cat /var/log/lab-desktop-ready'"
Remove-Item $ciFile -ErrorAction SilentlyContinue
