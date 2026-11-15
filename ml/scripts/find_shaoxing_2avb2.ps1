param(
    [string]$ShaoxingRoot = (Join-Path (Split-Path -Parent $PSScriptRoot) "datasets/raw/shaoxing")
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $ShaoxingRoot -PathType Container)) {
    throw "Shaoxing directory not found: $ShaoxingRoot"
}

$headers = @(Get-ChildItem -LiteralPath $ShaoxingRoot -Filter "*.hea" -File -Recurse)
if ($headers.Count -eq 0) {
    Write-Output "No WFDB .hea headers found under: $ShaoxingRoot"
    exit 0
}

# Shaoxing headers commonly store diagnoses as numeric SNOMED CT codes.
$name = 'SR'
$code = '426783006'

$namePattern = [regex]::Escape($name)
$codePattern = [regex]::Escape($code)

$pattern = "(?i)(?<![A-Za-z0-9])${namePattern}(?![A-Za-z0-9])|(?<!\d)${codePattern}(?!\d)"
$hitLines = @(
    foreach ($header in $headers) {
        Select-String -LiteralPath $header.FullName -Pattern $pattern
    }
)

$acronymRecords = @(
    $hitLines |
        Where-Object { $_.Line -match "(?i)\${name}\b" } |
        Select-Object -ExpandProperty Path -Unique
)
$snomedRecords = @(
    $hitLines |
        Where-Object { $_.Line -match "(?<!\d)$code(?!\d)" } |
        Select-Object -ExpandProperty Path -Unique
)
$matchingRecords = @($hitLines | Select-Object -ExpandProperty Path -Unique)

Write-Output "Shaoxing WFDB headers scanned: $($headers.Count)"
Write-Output "Headers containing $name acronym: $($acronymRecords.Count)"
Write-Output "Headers containing SNOMED CT ${code}: $($snomedRecords.Count)"
Write-Output "Unique headers with either match: $($matchingRecords.Count)"

if ($hitLines.Count -gt 0) {
    Write-Output ""
    Write-Output "Matching header lines:"
    $hitLines |
        Select-Object Path, LineNumber, Line |
        Format-List |
        Out-String -Width 240 |
        Write-Output
} else {
    Write-Output "No $name acronym or SNOMED CT $code found in Shaoxing .hea headers."
}
