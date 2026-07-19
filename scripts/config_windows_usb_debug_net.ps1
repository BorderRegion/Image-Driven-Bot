param(
    [string]$Address = "192.168.0.1",
    [int]$PrefixLength = 24,
    [string]$BoardAddress = "192.168.0.2",
    [switch]$ListOnly
)

$ErrorActionPreference = "Stop"

function Test-Admin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-CandidateAdapters {
    Get-NetAdapter |
        Where-Object {
            $_.Status -ne "Disabled" -and
            $_.InterfaceDescription -match "RNDIS|Remote NDIS|USB.*Ethernet|Ethernet.*USB|CDC|NCM|ECM|Gadget|Linux USB" -and
            $_.InterfaceDescription -notmatch "VMware|VirtualBox|Hyper-V|WSL|TAP|Wintun"
        } |
        Sort-Object ifIndex
}

$candidates = @(Get-CandidateAdapters)
if ($ListOnly) {
    $candidates | Format-Table -AutoSize ifIndex,Name,InterfaceDescription,Status,LinkSpeed,MacAddress
    exit 0
}

if ($candidates.Count -eq 0) {
    Write-Host "No USB/RNDIS Ethernet adapter was found."
    Write-Host "Open Device Manager and check whether the Atlas board appears as a USB Ethernet/RNDIS device."
    Write-Host "Current adapters:"
    Get-NetAdapter | Sort-Object ifIndex | Format-Table -AutoSize ifIndex,Name,InterfaceDescription,Status
    exit 2
}

if ($candidates.Count -gt 1) {
    Write-Host "Multiple candidate USB Ethernet adapters found; using the first one:"
    $candidates | Format-Table -AutoSize ifIndex,Name,InterfaceDescription,Status
}

$adapter = $candidates[0]
Write-Host "Using adapter: $($adapter.Name) [$($adapter.InterfaceDescription)]"

if (-not (Test-Admin)) {
    Write-Host "This script must run as Administrator to change IP settings."
    Write-Host "Right-click PowerShell and Run as administrator, then run this script again."
    exit 5
}

Get-NetIPAddress -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -like "192.168.0.*" -or $_.PrefixOrigin -eq "Manual" } |
    Remove-NetIPAddress -Confirm:$false -ErrorAction SilentlyContinue

New-NetIPAddress -InterfaceIndex $adapter.ifIndex -IPAddress $Address -PrefixLength $PrefixLength -Type Unicast | Out-Null
Set-DnsClientServerAddress -InterfaceIndex $adapter.ifIndex -ResetServerAddresses -ErrorAction SilentlyContinue

Write-Host "Configured $($adapter.Name) as $Address/$PrefixLength"
Write-Host "Testing board dashboard http://$BoardAddress:10032 ..."

try {
    $response = Invoke-WebRequest -UseBasicParsing -Uri "http://$BoardAddress:10032/api/state" -TimeoutSec 5
    Write-Host "Dashboard API OK: HTTP $($response.StatusCode), $($response.Content.Length) bytes"
} catch {
    Write-Host "Dashboard API not reachable yet: $($_.Exception.Message)"
    Write-Host "Check cable, Device Manager, and board usb0 state."
}
