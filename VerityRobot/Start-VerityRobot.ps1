$ErrorActionPreference = 'Stop'
$base = $PSScriptRoot
if (!(Test-Path -LiteralPath (Join-Path $base 'main\Verity Robot.exe') -PathType Leaf)) {
    $installed = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'VerityRobot'
    if (Test-Path -LiteralPath (Join-Path $installed 'main\Verity Robot.exe') -PathType Leaf) {
        $base = $installed
    }
}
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
function Get-UpdateHash($path) {
    $stream = [IO.File]::OpenRead($path)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') }
    finally { $sha.Dispose(); $stream.Dispose() }
}
function Install-VerityUpdate($target, $package, $backup, $previous, $updated) {
    $current = (Get-UpdateHash $target)
    if ($current -ne $previous) { return }
    if ((Get-UpdateHash $package) -ne $updated) { throw 'Recovery update checksum mismatch.' }
    $stage = Join-Path (Split-Path $target) ([guid]::NewGuid().ToString() + '.new')
    try {
        [IO.File]::Copy($package,$stage)
        if ((Get-UpdateHash $stage) -ne $updated) { throw 'Update copy failed verification.' }
        [IO.File]::Replace($stage,$target,$backup)
    } finally {
        if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage }
    }
}
$gate = New-Object System.Threading.Mutex($false, 'Local\VerityRobotDesktopLauncher')
$owned = $false
try {
    try { $owned = $gate.WaitOne(15000) }
    catch [System.Threading.AbandonedMutexException] { $owned = $true }
    if (!$owned) { return }
    $running = @(Get-Process -Name 'Verity Robot' -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -eq $app[0].FullName })
    if ($running.Count) {
        $window = $running | Where-Object { $_.MainWindowHandle -ne 0 } | Select-Object -First 1
        if ($window) {
            Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class VerityWindow { [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h); [DllImport("user32.dll")] public static extern bool ShowWindowAsync(IntPtr h,int n); [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h); }'
            $handle = $window.MainWindowHandle
            if ([VerityWindow]::IsIconic($handle)) { [void][VerityWindow]::ShowWindowAsync($handle,9) }
            [void][VerityWindow]::SetForegroundWindow($handle)
        }
        return
    }
    $package = Join-Path $PSScriptRoot '发布/pick-recovery-20261206/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-pick-recovery-20261206.bak') '4D23361892867B90DF77817BD2F9BD2FFCB39C475FEED3CD4C3071ABEC6D8040' '90118AF7D80E78A94F47186B0783913D8585C0F6AA54E427BC0C907C43BA4A8B'
    }
    $package = Join-Path $PSScriptRoot '发布/指定点位微调-20261206/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-trim20.bak') '90118AF7D80E78A94F47186B0783913D8585C0F6AA54E427BC0C907C43BA4A8B' 'C7412D002BE1A22881537941B3DCB37DB284DCF3B34C79D52E0271FE86A7E2AC'
    }
    $package = Join-Path $PSScriptRoot '发布/指定点位扩围-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-range-20261207.bak') 'C7412D002BE1A22881537941B3DCB37DB284DCF3B34C79D52E0271FE86A7E2AC' '30F045890B36578BD660590C549871A2044E6FB7346FB4F9674A8768C89A00EA'
    }
    $package = Join-Path $PSScriptRoot '发布/微调保存修复-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-trim-save-20261207.bak') '30F045890B36578BD660590C549871A2044E6FB7346FB4F9674A8768C89A00EA' 'DD932E14F3D219D326F6DD82B2D087B218DF7A0D31F65B6C2A1DE772CA31F128'
    }
    $package = Join-Path $PSScriptRoot '发布/连续悬停与操作日志-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-hover-log-20261207.bak') 'DD932E14F3D219D326F6DD82B2D087B218DF7A0D31F65B6C2A1DE772CA31F128' '30EF03DF5797800FB6C185D144EA2F48ED03D34C0B205E3BD286E60D1B1B2818'
    }
    $package = Join-Path $PSScriptRoot '发布/控制窗口日志-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-console-20261207.bak') '30EF03DF5797800FB6C185D144EA2F48ED03D34C0B205E3BD286E60D1B1B2818' '8F92A5E49F71480F761306139336AFC36621DED9AA1E955A03671C28E4637FD7'
    }
    $temp = Join-Path $main 'logs\temp'
    New-Item -ItemType Directory -Path $temp -Force | Out-Null
    $env:TEMP = $temp
    $env:TMP = $temp
    Remove-Item Env:PYTHONHOME,Env:PYTHONPATH -ErrorAction SilentlyContinue
    $font = Join-Path $env:WINDIR 'Fonts\arial.ttf'
    if (Test-Path -LiteralPath $font) { Copy-Item -LiteralPath $font -Destination (Join-Path $main 'Arial.ttf') }
    Start-Process -FilePath $app[0].FullName -WorkingDirectory $main
    
} finally {
    if ($owned) { $gate.ReleaseMutex() }
    $gate.Dispose()
}
