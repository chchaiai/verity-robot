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
    $package = Join-Path $PSScriptRoot '发布/执行状态与通信-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-execution-sync-20261207.bak') '8F92A5E49F71480F761306139336AFC36621DED9AA1E955A03671C28E4637FD7' 'DF2F95D7747DF7D749AF7C5AF0CCF9AE19F64A11D66A9A5F18868928F8CE4A7A'
    }
    $package = Join-Path $PSScriptRoot '发布/直达搬运-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-direct-transfer-20261207.bak') 'DF2F95D7747DF7D749AF7C5AF0CCF9AE19F64A11D66A9A5F18868928F8CE4A7A' '620F77F9EB4EF74F2F5525A44743F1C0D348F6C8688FEE3FCF069FB3A182CDDD'
    }
    $package = Join-Path $PSScriptRoot '发布/操作日志-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-operation-audit-20261207.bak') '620F77F9EB4EF74F2F5525A44743F1C0D348F6C8688FEE3FCF069FB3A182CDDD' 'BDB7DF50ED9599616B9571576D2807423EDF16ED4B20BE457DBD3FECE4671564'
    }
    $package = Join-Path $PSScriptRoot '发布/操作日志线程修复-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-operation-writer-20261207.bak') 'BDB7DF50ED9599616B9571576D2807423EDF16ED4B20BE457DBD3FECE4671564' '157E1EDA6389C27B21CA54E14EAF9C10C5286D252BE8CE45D12C02211585DE20'
    }
    $package = Join-Path $PSScriptRoot '发布/操作日志入口-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-operation-entry-20261207.bak') '157E1EDA6389C27B21CA54E14EAF9C10C5286D252BE8CE45D12C02211585DE20' 'E4CCBE32E7F817F558C264227E5F586925AE869C5AA8E386BBCE8AA7AFB73B61'
    }
    $package = Join-Path $PSScriptRoot '发布/吸附与视觉复核-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-vacuum-review-20261207.bak') 'E4CCBE32E7F817F558C264227E5F586925AE869C5AA8E386BBCE8AA7AFB73B61' 'E8E79A04ED0B380D5AD9EB736A36378A9071F65B0661E1B1F872E879BE5A5080'
    }
    $package = Join-Path $PSScriptRoot '发布/移除手掌检测-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-remove-hand-20261207.bak') 'E8E79A04ED0B380D5AD9EB736A36378A9071F65B0661E1B1F872E879BE5A5080' '7D4295F0088C0423E419C12202529FA58BC6A7E9C8E397204CCC4B55330C0E1B'
    }
    $package = Join-Path $PSScriptRoot '发布/持子横移与落子复核-20261207/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-carry-review-20261207.bak') '7D4295F0088C0423E419C12202529FA58BC6A7E9C8E397204CCC4B55330C0E1B' '5821AFE443FC31A7117507C01F63B7481E50809E42F28621F6EDBC572471357F'
    }
    $package = Join-Path $PSScriptRoot '发布/停靠复检与自动重试-20261208/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-park-retry-20261208.bak') '5821AFE443FC31A7117507C01F63B7481E50809E42F28621F6EDBC572471357F' '7A1AA19605DB00F0F06347D6BEEE7CF959B2986BC1AB235265CDA58659E74417'
    }
    $package = Join-Path $PSScriptRoot '发布/棋盘偏移后续局-20261208/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-board-shift-20261208.bak') '7A1AA19605DB00F0F06347D6BEEE7CF959B2986BC1AB235265CDA58659E74417' '8EF9814B948E98BC02345BB2D45B21107010F227CA3FD54A7F1D2D800EA466F3'
    }
    $package = Join-Path $PSScriptRoot '发布/河界与棋子定位-20261208/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-river-vision-20261208.bak') '8EF9814B948E98BC02345BB2D45B21107010F227CA3FD54A7F1D2D800EA466F3' 'DA0CB75FD77E241DEA8D717F3245BA9DFBD11C60CAB7D53DD2155B3637DBE13F'
    }
    $package = Join-Path $PSScriptRoot '发布/棋盘中心250-20261208/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-board-center-250-20261208.bak') 'DA0CB75FD77E241DEA8D717F3245BA9DFBD11C60CAB7D53DD2155B3637DBE13F' '601F358B6F1349F7B1F5270E24359D746D1910233C6EC126CBF20A12275C037A'
    }
    $package = Join-Path $PSScriptRoot '发布/结束暂停对局-20261208/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-end-paused-game-20261208.bak') '601F358B6F1349F7B1F5270E24359D746D1910233C6EC126CBF20A12275C037A' '2C1635DE6B81E66EB35ADF1BA9C28349C31CE45421A4E4F5C15085DC56AF0085'
    }
    $package = Join-Path $PSScriptRoot '发布/对弈语音-20261208/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-game-voice-20261208.bak') '2C1635DE6B81E66EB35ADF1BA9C28349C31CE45421A4E4F5C15085DC56AF0085' '31E5B0131D1E79C35B6452C0478FEF409A872525AF3A538861609ECE4DF0128A'
    }
    $package = Join-Path $PSScriptRoot '发布/移除制作样本入口-20261208/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-remove-sample-20261208.bak') '31E5B0131D1E79C35B6452C0478FEF409A872525AF3A538861609ECE4DF0128A' 'A428ABC920B8726DD128B3CD3289A46DF9F626A0547D22C0295200081D824BB5'
    }
    $package = Join-Path $PSScriptRoot '发布/移除点位工具按钮-20261208/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-remove-point-buttons-20261208.bak') 'A428ABC920B8726DD128B3CD3289A46DF9F626A0547D22C0295200081D824BB5' 'D156F9BB296553A95A7289428AC442A605034854C9BAC265339E7889107FC7A2'
    }
    $package = Join-Path $PSScriptRoot '发布/历史棋局修复-20261208/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-game-history-20261208.bak') 'D156F9BB296553A95A7289428AC442A605034854C9BAC265339E7889107FC7A2' '3AD3E5B2DBFF46F8351E4E22C318263C9FC04C0413C9FF72F10DDC7AE4C8137C'
    }
    $package = Join-Path $PSScriptRoot '发布/开局棋盘定位修复-20261208/Verity Robot.exe'
    if (Test-Path -LiteralPath $package) {
        Install-VerityUpdate $app[0].FullName $package (Join-Path $base 'Verity Robot-before-opening-camera-20261208.bak') '3AD3E5B2DBFF46F8351E4E22C318263C9FC04C0413C9FF72F10DDC7AE4C8137C' '070E96C37689E5520F942A64A9A42710E928E44244394257E8FBE325B7168496'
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
