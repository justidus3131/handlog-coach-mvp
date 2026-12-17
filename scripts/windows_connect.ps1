<#
.SYNOPSIS
    HandLog Coach MVP - Windows 노트북 브리지 원클릭 연결 스크립트
.DESCRIPTION
    원격 서버(RTX PRO 5000 / GB10)의 HandLog Coach 서버(8000포트)를
    SSH 로컬 포트포워딩으로 연결하고, 필요 시 Android USB adb reverse를 설정합니다.
.EXAMPLE
    .\scripts\windows_connect.ps1 -ServerHost "mgame@your-server-ip"
    .\scripts\windows_connect.ps1 -ServerHost "mgame@your-server-ip" -UseAdbReverse
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$ServerHost,

    [int]$LocalPort = 8000,
    [int]$RemotePort = 8000,
    [int]$SshPort = 22,
    [switch]$UseAdbReverse,
    [switch]$NoBrowser
)

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host " HandLog Coach MVP - Windows Laptop Bridge" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

if ($UseAdbReverse) {
    Write-Host "[1/3] Android USB adb reverse 설정 중 (tcp:$LocalPort -> tcp:$LocalPort)..." -ForegroundColor Yellow
    $adb = Get-Command adb -ErrorAction SilentlyContinue
    if (-not $adb) {
        Write-Warning "adb를 찾을 수 없습니다. Android Platform-Tools를 설치하거나, Android USB 웹캠(UVC/DroidCam) 방식을 사용하세요."
    } else {
        adb devices
        adb reverse "tcp:$LocalPort" "tcp:$LocalPort"
        Write-Host "  -> Android Chrome에서 http://localhost:$LocalPort/phone 을 여세요." -ForegroundColor Green
    }
} else {
    Write-Host "[1/3] Android USB 웹캠 모드 (UVC / DroidCam / scrcpy)" -ForegroundColor Green
    Write-Host "  -> 폰을 USB로 연결하고 '웹캠' 모드를 켠 뒤, 노트북 브라우저에서 폰 카메라를 선택하세요."
}

$url = "http://localhost:$LocalPort"
if (-not $NoBrowser) {
    Write-Host "[2/3] 작업대 UI 열기 예정: $url (SSH 연결 후 2초 뒤 브라우저 자동 실행)" -ForegroundColor Yellow
    Start-Job -ScriptBlock {
        param($targetUrl)
        Start-Sleep -Seconds 2
        Start-Process $targetUrl
    } -ArgumentList $url | Out-Null
}

Write-Host "[3/3] 원격 서버 SSH 터널 연결 시작 ($ServerHost)..." -ForegroundColor Cyan
Write-Host "  종료하려면 Ctrl+C 를 누르세요." -ForegroundColor DarkGray
Write-Host "  (암호화 SSH 터널 경유, 상용 외부 API 전송 0 byte)" -ForegroundColor DarkGray

ssh -N -L "${LocalPort}:127.0.0.1:${RemotePort}" -p $SshPort $ServerHost
