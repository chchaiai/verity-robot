$ErrorActionPreference = 'Stop'
$base = $PSScriptRoot
$drive = [IO.Path]::GetPathRoot($base)
# Keep the working directory on the same physical volume as the PyInstaller files.
if ($drive -match '^[A-Za-z]:\\$') {
    Add-Type -TypeDefinition 'using System.Runtime.InteropServices; using System.Text; public static class VerityRobotDosPath { [DllImport("kernel32.dll", EntryPoint="QueryDosDeviceW", CharSet=CharSet.Unicode)] public static extern uint Get(string drive, StringBuilder target, int length); }'
    $target = New-Object Text.StringBuilder 32768
    if ([VerityRobotDosPath]::Get($drive.Substring(0,2),$target,$target.Capacity)) {
        $mapping = $target.ToString()
        if ($mapping.StartsWith('\??\') -and $mapping.Substring(4) -match '^[A-Za-z]:\\') {
            $real = $mapping.Substring(4)
            $remainder = $base.Substring($drive.Length)
            $base = if ($remainder) { Join-Path $real $remainder } else { $real }
        }
    }
}
$main = Join-Path $base 'main'
$app = @(Get-ChildItem -LiteralPath $main -Filter '*.exe' -File)
if ($app.Count -ne 1) { throw 'Extract the whole ZIP into a writable local folder.' }
$temp = Join-Path $main 'logs\temp'
New-Item -ItemType Directory -Path $temp -Force | Out-Null
$env:TEMP = $temp
$env:TMP = $temp
Remove-Item Env:PYTHONHOME,Env:PYTHONPATH -ErrorAction SilentlyContinue
$font = Join-Path $env:WINDIR 'Fonts\arial.ttf'
if (Test-Path -LiteralPath $font) { Copy-Item -LiteralPath $font -Destination (Join-Path $main 'Arial.ttf') }
Start-Process -FilePath $app[0].FullName -WorkingDirectory $main

