# Start the built app with a real window, let it settle, then close it the way a
# user does (the window's close button: WM_CLOSE), so the app saves on the way out.
param([string]$Exe, [int]$Settle = 20)

$p = Start-Process -FilePath $Exe -PassThru
$deadline = (Get-Date).AddSeconds(300)
while ($p.MainWindowHandle -eq 0) {
    if ($p.HasExited) { throw "the app exited before showing a window (code $($p.ExitCode))" }
    if ((Get-Date) -gt $deadline) { $p.Kill(); throw "no window after 300 s" }
    Start-Sleep -Milliseconds 250
    $p.Refresh()
}
$up = [int]((Get-Date) - $p.StartTime).TotalSeconds
Write-Host "window up after $up s"
Start-Sleep -Seconds $Settle
if ($p.HasExited) { throw "the app quit by itself (code $($p.ExitCode))" }
[void]$p.CloseMainWindow()
if (-not $p.WaitForExit(180000)) { $p.Kill(); throw "the app did not close within 180 s" }
Write-Host "closed, exit code $($p.ExitCode)"
