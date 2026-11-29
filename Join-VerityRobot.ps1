param([string]$DownloadDirectory = $PSScriptRoot)
$ErrorActionPreference = 'Stop'
$folder = (Resolve-Path -LiteralPath $DownloadDirectory).Path
$archive = 'VerityRobot-Windows-x64-20261129.zip'
$output = Join-Path $folder $archive
if (Test-Path -LiteralPath $output) { throw 'The ZIP already exists.' }
$checks = @{}
foreach ($line in Get-Content -LiteralPath (Join-Path $folder 'SHA256SUMS.txt')) {
    if ($line -match '^([a-fA-F0-9]{64})  ([a-zA-Z0-9.-]+)$') { $checks[$Matches[2]] = $Matches[1] }
}
$parts = @(1..12 | ForEach-Object { "$archive.part{0:D2}" -f $_ })
foreach ($name in $parts) {
    if ((Get-FileHash -LiteralPath (Join-Path $folder $name) -Algorithm SHA256).Hash -ne $checks[$name]) {
        throw "SHA-256 check failed for $name"
    }
}
$partial = "$output.partial"
$stream = [IO.File]::Open($partial, 'CreateNew', 'Write', 'None')
try {
    foreach ($name in $parts) {
        $inputStream = [IO.File]::OpenRead((Join-Path $folder $name))
        try { $inputStream.CopyTo($stream, 4194304) } finally { $inputStream.Dispose() }
    }
} finally { $stream.Dispose() }
if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $checks[$archive]) {
    throw "SHA-256 check failed for $partial"
}
Move-Item -LiteralPath $partial -Destination $output
Write-Output $output


