param(
    [string]$ProjectRoot = "D:\orchard_farmer_group1",
    [string]$VideoPath = "C:\Users\ASUS\Desktop\test_video.mp4",
    [int]$CameraIndex = -1,
    [string]$CarHost = "192.168.5.100",
    [int]$CarUdpPort = 8892,
    [int]$MaxFrames = 0,
    [switch]$RestartExisting,
    [switch]$NoObstacleSidecar
)

$ErrorActionPreference = "Stop"

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$RuntimeDir = Join-Path $ProjectRoot "reid\runtime"
$RunLive = Join-Path $RuntimeDir "run_live_camera_target_state_pipeline.py"
$UdpBridge = Join-Path $RuntimeDir "run_attention_tracks_udp_bridge.py"
$OutDir = Join-Path $RuntimeDir "results\attention_shadow_pc_sender"
$TmpDir = Join-Path $ProjectRoot "temp\attention_shadow_pc_sender"
$LatestJson = Join-Path $TmpDir "latest_vision_tracks.json"
$AuditJsonl = Join-Path $TmpDir "vision_tracks_audit.jsonl"
$SentJsonl = Join-Path $TmpDir "vision_tracks_udp_sent.jsonl"

New-Item -ItemType Directory -Force $OutDir, $TmpDir | Out-Null

if (!(Test-Path $Python)) { throw "Python not found: $Python" }
if (!(Test-Path $RunLive)) { throw "Missing runtime script: $RunLive" }
if (!(Test-Path $UdpBridge)) { throw "Missing UDP bridge script: $UdpBridge" }
if ($CameraIndex -lt 0 -and !(Test-Path $VideoPath)) { throw "Video source not found: $VideoPath" }

if ($RestartExisting) {
    Get-CimInstance Win32_Process |
        Where-Object {
            $_.CommandLine -like "*run_live_camera_target_state_pipeline.py*" -or
            $_.CommandLine -like "*run_attention_tracks_udp_bridge.py*"
        } |
        ForEach-Object {
            Write-Host "Stopping existing process $($_.ProcessId): $($_.CommandLine)"
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        }
    Start-Sleep -Seconds 1
}

Remove-Item $LatestJson, $AuditJsonl, $SentJsonl -ErrorAction SilentlyContinue

$LiveArgs = @(
    $RunLive,
    "--out-dir", $OutDir,
    "--write-video",
    "--attention-tracks-json-out", $LatestJson,
    "--attention-tracks-jsonl-out", $AuditJsonl
)

if ($CameraIndex -ge 0) {
    $LiveArgs += @("--camera-index", [string]$CameraIndex)
} else {
    $LiveArgs += @("--video-path", $VideoPath)
}

if ($MaxFrames -gt 0) {
    $LiveArgs += @("--max-frames", [string]$MaxFrames)
}

if (-not $NoObstacleSidecar) {
    $ObstacleModel = Join-Path $ProjectRoot "yolo11n.pt"
    if (Test-Path $ObstacleModel) {
        $LiveArgs += @(
            "--obstacle-sidecar", "detect",
            "--obstacle-model", $ObstacleModel,
            "--obstacle-show-bboxes"
        )
    } else {
        Write-Warning "Obstacle model not found: $ObstacleModel; sending person tracks only."
    }
}

$LiveOut = Join-Path $TmpDir "pc_live_pipeline.out.log"
$LiveErr = Join-Path $TmpDir "pc_live_pipeline.err.log"
$SendOut = Join-Path $TmpDir "udp_sender.out.log"
$SendErr = Join-Path $TmpDir "udp_sender.err.log"

$LiveProc = Start-Process -FilePath $Python `
    -ArgumentList $LiveArgs `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $LiveOut `
    -RedirectStandardError $LiveErr `
    -WindowStyle Hidden `
    -PassThru

Write-Host "Started PC vision pipeline PID=$($LiveProc.Id)"
Write-Host "Waiting for latest vision tracks: $LatestJson"

$Deadline = (Get-Date).AddSeconds(60)
while (!(Test-Path $LatestJson)) {
    if ((Get-Date) -gt $Deadline) {
        throw "Timed out waiting for $LatestJson. Check $LiveErr"
    }
    Start-Sleep -Milliseconds 500
}

$SendArgs = @(
    $UdpBridge,
    "--input", $LatestJson,
    "--udp-host", $CarHost,
    "--udp-port", [string]$CarUdpPort,
    "--send-hz", "15",
    "--out-jsonl", $SentJsonl
)

$SendProc = Start-Process -FilePath $Python `
    -ArgumentList $SendArgs `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $SendOut `
    -RedirectStandardError $SendErr `
    -WindowStyle Hidden `
    -PassThru

$Status = [ordered]@{
    shadow_only = $true
    contains_control_command = $false
    does_not_publish_velocity_topics = @("/cmd_vel", "/car_cmd_vel", "/track_cmd_vel")
    project_root = $ProjectRoot
    video_path = $VideoPath
    camera_index = $CameraIndex
    car_udp_target = "$CarHost`:$CarUdpPort"
    out_dir = $OutDir
    latest_json = $LatestJson
    audit_jsonl = $AuditJsonl
    sent_jsonl = $SentJsonl
    live_pid = $LiveProc.Id
    udp_sender_pid = $SendProc.Id
    live_stdout = $LiveOut
    live_stderr = $LiveErr
    udp_stdout = $SendOut
    udp_stderr = $SendErr
}

$StatusPath = Join-Path $TmpDir "pc_sender_status.json"
$Status | ConvertTo-Json -Depth 5 | Set-Content -Path $StatusPath -Encoding UTF8

Write-Host "Started UDP sender PID=$($SendProc.Id)"
Write-Host "Status: $StatusPath"
Write-Host "This is SHADOW ONLY. It does not publish vehicle velocity commands."
