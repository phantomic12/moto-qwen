param(
    [int]$FreshSeconds = 300,
    [switch]$SelfTest
)
$ErrorActionPreference = 'SilentlyContinue'
$now = Get-Date

function Age($t) {
    if (-not $t) { return 'never' }
    $d = $now - $t
    if ($d.TotalSeconds -lt 0)  { return 'future?' }
    if ($d.TotalSeconds -lt 90) { return ('{0:N0}s' -f $d.TotalSeconds) }
    if ($d.TotalMinutes -lt 90) { return ('{0:N0}m' -f $d.TotalMinutes) }
    if ($d.TotalHours -lt 48)   { return ('{0:N0}h{1:N0}m' -f [math]::Floor($d.TotalHours), $d.Minutes) }
    return ('{0:N0}d' -f $d.TotalDays)
}

# A node only counts as a live attach if it has not been removed since it arrived
# AND, if it is in a failed state, it arrived recently. A port that fails its reset
# keeps the device node present with no removal timestamp, so status alone lies.
function Classify([string]$status, $arr, $rem) {
    if ($rem -and $arr -and ($rem -ge $arr)) {
        return ('STALE|removed ' + (Age $rem) + ' ago')
    }
    if ($status -eq 'OK') {
        return 'LIVE|enumerated'
    }
    if ($status -eq 'Error' -or $status -eq 'Degraded') {
        if ($arr -and (($now - $arr).TotalSeconds -le $FreshSeconds)) {
            return ('LIVE|reset failed, but it only appeared ' + (Age $arr) + ' ago')
        }
        return ('STALE|failed node that arrived ' + (Age $arr) + ' ago and was never removed - latched port, not a live attach')
    }
    return ('STALE|not present (' + $status + ')')
}

if ($SelfTest) {
    $t = $now
    $cases = @(
        @{ n = 'latched failed node (Error, arrived 19h ago, never removed)'; s = 'Error';   a = $t.AddHours(-19); r = $null;               want = 'STALE' },
        @{ n = 'fresh reset failure (Error, arrived 4s ago)';                s = 'Error';   a = $t.AddSeconds(-4); r = $null;               want = 'LIVE'  },
        @{ n = 'phone that enumerated fine 2h ago';                          s = 'OK';      a = $t.AddHours(-2);   r = $null;               want = 'LIVE'  },
        @{ n = 'unplugged ghost (Unknown, removed after arrival)';           s = 'Unknown'; a = $t.AddHours(-20);  r = $t.AddHours(-19.5);  want = 'STALE' },
        @{ n = 'failing node older than the freshness window, then unplugged'; s = 'Error'; a = $t.AddHours(-3);   r = $t.AddHours(-1);     want = 'STALE' }
    )
    $bad = 0
    foreach ($c in $cases) {
        $got = ((Classify $c.s $c.a $c.r) -split '\|', 2)[0]
        $ok = ($got -eq $c.want)
        if (-not $ok) { $bad++ }
        Write-Output (('{0}  {1} -> {2}' -f $(if ($ok) { 'PASS' } else { 'FAIL' }), $c.n, $got))
    }
    Write-Output ''
    if ($bad -gt 0) { Write-Output "SELFTEST FAILED ($bad)"; exit 1 }
    Write-Output 'SELFTEST PASSED 5/5'
    exit 0
}

function Port($id) {
    $loc = (Get-PnpDeviceProperty -InstanceId $id -KeyName 'DEVPKEY_Device_LocationInfo').Data
    $par = (Get-PnpDeviceProperty -InstanceId $id -KeyName 'DEVPKEY_Device_Parent').Data
    $par = ($par -replace '^USB\\', '') -replace '&[0-9A-Fa-f]+&0&0$', ''
    return "$loc  parent=$par"
}

$cands = @(Get-PnpDevice | Where-Object {
    $_.InstanceId -match '^USB\\VID_(22B8|0000)' -and $_.InstanceId -notmatch '&MI_'
})

$live  = @()
$stale = @()
foreach ($d in $cands) {
    $arr = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_LastArrivalDate').Data
    $rem = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_LastRemovalDate').Data
    $c = Classify $d.Status $arr $rem
    $kind, $why = $c -split '\|', 2
    $rec = [pscustomobject]@{ Id = $d.InstanceId; Name = $d.FriendlyName; Status = $d.Status; Arr = $arr; Rem = $rem; Why = $why }
    if ($kind -eq 'LIVE') { $live += $rec } else { $stale += $rec }
}

$working = @($live | Where-Object { $_.Status -eq 'OK' })
$failing = @($live | Where-Object { $_.Status -ne 'OK' })

Write-Output ''
Write-Output ('checked ' + $now.ToString('HH:mm:ss') + '   (a failed node counts as live only if it arrived within the last ' + $FreshSeconds + ' s)')
if ($working.Count -gt 0) {
    Write-Output 'VERDICT: phone ENUMERATED'
    foreach ($d in $working) {
        Write-Output ('  ' + $d.Id + '  [' + $d.Name + ']  ' + (Port $d.Id) + '  arrived ' + (Age $d.Arr) + ' ago')
    }
} elseif ($failing.Count -gt 0) {
    Write-Output 'VERDICT: phone ATTACHED BUT NOT ENUMERATING (port reset failed, descriptor never read)'
    foreach ($d in $failing) {
        Write-Output ('  ' + (Port $d.Id) + '  ' + $d.Why)
    }
} else {
    Write-Output 'VERDICT: nothing attached'
}

if ($stale.Count -gt 0) {
    Write-Output ''
    Write-Output ('ignored ' + $stale.Count + ' stale node(s) - these are history, not the cable in the port now:')
    foreach ($d in $stale) {
        $rm = if ($d.Rem) { 'removed ' + (Age $d.Rem) + ' ago' } else { 'never removed' }
        Write-Output ('  ' + $d.Id + '  ' + (Port $d.Id) + '  [' + $d.Status + ', arrived ' + (Age $d.Arr) + ' ago, ' + $rm + ']')
        Write-Output ('      ' + $d.Why)
    }
}

Write-Output ''
Write-Output 'adb devices:'
(& adb devices -l) | ForEach-Object { Write-Output ('  ' + $_) }
Write-Output 'fastboot devices:'
(& fastboot devices) | ForEach-Object { Write-Output ('  ' + $_) }
Write-Output ''
