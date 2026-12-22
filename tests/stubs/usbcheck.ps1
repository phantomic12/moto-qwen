# tests/stubs/usbcheck.ps1 - stand-in for the real usbcheck.ps1.
# One VERDICT line, in the exact format wait-and-flash.sh and doctor.sh parse.
# The real probe takes ~19 s because it walks every PnP device; this one is
# instant, which is the point: the suites test the parsing, not the enumeration.
Write-Output ''
Write-Output 'VERDICT: nothing attached'
