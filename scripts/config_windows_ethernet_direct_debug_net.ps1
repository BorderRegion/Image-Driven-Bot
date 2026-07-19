param(
    [string]$Address = "192.168.100.1",
    [int]$PrefixLength = 24,
    [string]$BoardAddress = "192.168.100.2",
    [string]$InterfaceAlias = "",
    [switch]$ListOnly
)

$ErrorActionPreference = "Stop"

function Test-Admin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-CandidateAdapters {
    if ($InterfaceAlias) {
        return @(Get-NetAdapter -Name $InterfaceAlias -ErrorAction Stop)
    }
    Get-NetAdapter |
        Where-Object {
            $_.Status -eq "Up" -and
            $_.InterfaceDescription -match "Ethernet|GbE|Realtek|USB.*LAN|USB.*Ethernet" -and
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
    Write-Host "No active physical Ethernet adapter was found."
    Get-NetAdapter | Sort-Object ifIndex | Format-Table -AutoSize ifIndex,Name,InterfaceDescription,Status
    exit 2
}

if ($candidates.Count -gt 1) {
    Write-Host "Multiple active Ethernet adapters found; using the first one:"
    $candidates | Format-Table -AutoSize ifIndex,Name,InterfaceDescription,Status
}

$adapter = $candidates[0]
Write-Host "Using adapter: $($adapter.Name) [$($adapter.InterfaceDescription)]"

if (-not (Test-Admin)) {
    Write-Host "This script must run as Administrator to change IP settings."
    Write-Host "Right-click PowerShell and Run as administrator, then run this script again."
    exit 5
}

$existing = Get-NetIPAddress -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -eq $Address }

if (-not $existing) {
    New-NetIPAddress -InterfaceIndex $adapter.ifIndex -IPAddress $Address -PrefixLength $PrefixLength -Type Unicast | Out-Null
    Write-Host "Added $Address/$PrefixLength to $($adapter.Name)"
} else {
    Write-Host "$Address already exists on $($adapter.Name)"
}

Write-Host "Testing board dashboard http://$BoardAddress:10032 ..."
try {
    $response = Invoke-WebRequest -UseBasicParsing -Uri "http://$BoardAddress:10032/api/state" -TimeoutSec 5
    Write-Host "Dashboard API OK: HTTP $($response.StatusCode), $($response.Content.Length) bytes"
} catch {
    Write-Host "Dashboard API not reachable yet: $($_.Exception.Message)"
    Write-Host "Check cable and board service: combat-robot-ethernet-debug-net.service"
}
