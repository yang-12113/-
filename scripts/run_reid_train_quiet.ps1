param(
    [string]$Root = "D:\orchard_farmer_group1"
)

$py = "$Root\.venv_reid\Scripts\python.exe"
$logDir = "$Root\reid\outputs\logs"
$outDir = "$Root\reid\outputs\osnet_smoke"

New-Item -ItemType Directory -Force -Path $logDir | Out-Null

Write-Host "[1/4] verify torchreid..."
cmd /c """$py"" -W ignore -c ""import torchreid; print(torchreid.__file__)"" > ""$logDir\verify_torchreid_final.log"" 2>&1"
if ($LASTEXITCODE -ne 0) {
    Write-Host "torchreid verify failed. See $logDir\verify_torchreid_final.log"
    exit $LASTEXITCODE
}

Write-Host "[2/4] run training..."
cmd /c """$py"" -W ignore ""$Root\scripts\reid_train_osnet.py"" > ""$logDir\reid_train_osnet.log"" 2>&1"
$trainExit = $LASTEXITCODE

Write-Host "[3/4] dump output tree..."
if (Test-Path $outDir) {
    Get-ChildItem $outDir -Recurse |
        Select-Object FullName, Length, LastWriteTime |
        Out-File "$logDir\osnet_smoke_tree.log" -Encoding utf8
}

Write-Host "[4/4] tail train log..."
if (Test-Path "$logDir\reid_train_osnet.log") {
    Get-Content "$logDir\reid_train_osnet.log" -Tail 80
}

exit $trainExit
