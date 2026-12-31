#requires -Version 5.1
<#
.SYNOPSIS
  Legacy OpenVoice V2 / MeloTTS bootstrap stub (retired in NakaLive 0.7.8).
.DESCRIPTION
  As of 0.7.8, vendor/voice-mixer and OpenVoice V2 + MeloTTS have been removed.
  Supported ZH/EN voice tiers are installed through the application Settings UI
  or `launch_app.py --install-voice-tier`:
    - low / medium: GPT-SoVITS v2ProPlus (CPU / GPU FP32)
    - high: Fun-CosyVoice3-0.5B-2512 quantized
    - xhigh: IndexTTS 2.5 Q8_0 (audio.cpp)

  This file is kept only as a non-destructive compatibility guard so legacy
  callers receive a clear notice while preserving existing user data and
  historical migration files untouched.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$TargetDir = '',

    [Parameter(Mandatory = $false)]
    [string]$PythonExe = '',

    [Parameter(Mandatory = $false)]
    [string]$DataRoot = '',

    [Parameter(Mandatory = $false)]
    [ValidateSet('auto', 'cpu', 'gpu', 'cuda', 'rocm')]
    [string]$DeviceMode = 'auto',

    [Parameter(Mandatory = $false)]
    [ValidateSet('auto', 'cn', 'global')]
    [string]$MirrorMode = 'auto',

    [switch]$WithCosyVoice,

    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
try {
    [Console]::OutputEncoding = $Utf8NoBom
} catch { }

$StorageCommon = Join-Path $PSScriptRoot 'storage_common.ps1'
if (Test-Path -LiteralPath $StorageCommon -PathType Leaf) {
    . $StorageCommon
}

$RetiredMessage = '旧版 OpenVoice V2 / voice-mixer 已在 0.7.8 移除，不再提供安装；请在 NakaLive 设置页或环境管理中安装当前档位受支持的中/英文语音引擎（标准/中档 GPT-SoVITS v2ProPlus、高档 CosyVoice3、超高档 IndexTTS 2.5）。已有历史配置与用户声音资产均保持原样不受影响。'

if ($CheckOnly) {
    $payload = @{
        ready = $false
        removed = $true
        checkpoints_ready = $false
        summary_zh = $RetiredMessage
    } | ConvertTo-Json -Compress
    Write-Output $payload
    exit 1
}

if (-not [string]::IsNullOrWhiteSpace($DataRoot) -and (Get-Command Write-OpenVtsFailureLog -ErrorAction SilentlyContinue)) {
    try {
        $null = Write-OpenVtsFailureLog -DataRoot $DataRoot -Component 'voicelab' -Stage 'legacy_retired' -Message $RetiredMessage -MirrorMode $MirrorMode -ExitCode 1
    } catch { }
}

Write-Output ("[ERROR] " + $RetiredMessage)
exit 1
