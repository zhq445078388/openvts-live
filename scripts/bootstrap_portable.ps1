#requires -Version 5.1
<#
.SYNOPSIS
  OpenVTS-Live portable Python 3.11.9 bootstrap / repair script.
.DESCRIPTION
  Downloads the Python 3.11.9 embeddable package with mainland China mirror
  fallback, verifies the official SHA256 digest, atomically swaps python_embeded\,
  configures python311._pth, bootstraps pip, and delegates runtime dependency
  installation to scripts\launch_app.py --maintain.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$DataDir = ''
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }

Add-Type -AssemblyName System.IO.Compression.FileSystem

$StorageCommon = Join-Path $PSScriptRoot 'storage_common.ps1'
if (-not (Test-Path -LiteralPath $StorageCommon -PathType Leaf)) {
    throw ("缺少存储公共模块：{0}" -f $StorageCommon)
}
. $StorageCommon

$ParentName = Split-Path -Leaf (Split-Path -Parent $PSScriptRoot)
$IsPackagedLayout = ((Split-Path -Leaf $PSScriptRoot) -eq 'app' -and $ParentName -eq 'runtime')
$IsWorkspaceWrapper = $false
$SrcRel = ''
if ($IsPackagedLayout) {
    $Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
    $PortableDir = Join-Path $Root 'runtime\python'
    $BackupDir = Join-Path $Root 'runtime\python.bak'
    $LaunchApp = Join-Path $Root 'runtime\app\launch_app.py'
    $DataRoot = Join-Path $Root 'data'
} else {
    $Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
    $RepoParent = Split-Path -Parent $Root
    if ((Test-Path -LiteralPath (Join-Path $RepoParent 'workspace') -PathType Container) -and (Test-Path -LiteralPath (Join-Path $RepoParent 'AGENTS.md') -PathType Leaf)) {
        $IsWorkspaceWrapper = $true
        $WorkspaceRoot = Join-Path $RepoParent 'workspace'
        $PortableDir = Join-Path $WorkspaceRoot 'python_embeded'
        $BackupDir = Join-Path $WorkspaceRoot 'python_embeded.bak'
        $DataRoot = Join-Path $WorkspaceRoot 'data'
        $SrcRel = '..\..\' + (Split-Path -Leaf $Root) + '\src'
    } else {
        $PortableDir = Join-Path $Root 'python_embeded'
        $BackupDir = Join-Path $Root 'python_embeded.bak'
        $DataRoot = Join-Path $Root 'data'
        $SrcRel = '..\src'
    }
    $LaunchApp = Join-Path $Root 'scripts\launch_app.py'
}
if (-not [string]::IsNullOrWhiteSpace($DataDir)) {
    $DataRoot = [System.IO.Path]::GetFullPath($DataDir)
}
$PortableParent = Split-Path -Parent $PortableDir
$PythonExe = Join-Path $PortableDir 'python.exe'
$PythonwExe = Join-Path $PortableDir 'pythonw.exe'
$PthFile = Join-Path $PortableDir 'python311._pth'
$SitePackages = Join-Path $PortableDir 'Lib\site-packages'
$LogDir = Join-Path $DataRoot 'logs'
$LogFile = Join-Path $LogDir 'launch.log'
$TempDir = ''
$OpLock = ''
$script:CurrentStage = '初始化'
$script:ActualSources = New-Object System.Collections.ArrayList
$script:LogWriteError = ''
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
try {
    [Console]::OutputEncoding = $Utf8NoBom
} catch { }
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

# Official SHA256 of python-3.11.9-embed-amd64.zip, verified against the
# python.org release page MD5 and sigstore bundle digest (2026-12-22).
$PythonZipSha256 = '009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b'
$PythonCoreFiles = @('python.exe', 'pythonw.exe', 'python311.dll', 'python311.zip')

$PythonOfficialUrls = @(
    'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip'
)
$PythonChinaUrls = @(
    'https://npmmirror.com/mirrors/python/3.11.9/python-3.11.9-embed-amd64.zip',
    'https://registry.npmmirror.com/-/binary/python/3.11.9/python-3.11.9-embed-amd64.zip',
    'https://mirrors.huaweicloud.com/python/3.11.9/python-3.11.9-embed-amd64.zip'
)

function Get-RedactedText {
    param([string]$Text)
    if ([string]::IsNullOrEmpty($Text)) { return '' }
    $value = [string]$Text
    $value = [Regex]::Replace($value, '(?i)(https?://)[^:/@\s]+:[^@\s]+@', '$1***@')
    $value = [Regex]::Replace($value, '(?i)([?&](?:key|api_key|apikey|token|access_token|auth|secret|sig|signature|sessdata|password)=)([^&\s]+)', '$1***')
    return $value
}

function Write-BootstrapLog {
    param([string]$Message)
    $ok = Write-OpenVtsDataLog -DataRoot $DataRoot -Component 'bootstrap' -Message $Message
    if (-not $ok) {
        $script:LogWriteError = [string]$script:OpenVtsLastLogError
    }
}

function Add-BootstrapActualSource {
    param([string]$Url)
    $display = Get-OpenVtsSourceDisplay -Url $Url
    if ([string]::IsNullOrWhiteSpace($display)) { return }
    if ($script:ActualSources -notcontains $display) {
        $null = $script:ActualSources.Add($display)
    }
}

function ConvertTo-BootstrapQuotedArgument {
    param([string]$Value)
    if ($null -eq $Value) { $Value = '' }
    if ($Value.Length -eq 0) { return '""' }
    if ($Value -notmatch '[\s"]') { return $Value }
    $builder = New-Object System.Text.StringBuilder
    $slash = [char]92
    [void]$builder.Append([char]34)
    $backslashes = 0
    foreach ($ch in $Value.ToCharArray()) {
        if ($ch -eq $slash) {
            $backslashes++
        } elseif ($ch -eq [char]34) {
            [void]$builder.Append($slash, ($backslashes * 2) + 1)
            [void]$builder.Append([char]34)
            $backslashes = 0
        } else {
            if ($backslashes -gt 0) {
                [void]$builder.Append($slash, $backslashes)
                $backslashes = 0
            }
            [void]$builder.Append($ch)
        }
    }
    if ($backslashes -gt 0) { [void]$builder.Append($slash, ($backslashes * 2)) }
    [void]$builder.Append([char]34)
    return $builder.ToString()
}

function Invoke-BootstrapNativeCapture {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [string]$WorkingDirectory = ''
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $quoted = @()
    foreach ($arg in $Arguments) {
        $quoted += (ConvertTo-BootstrapQuotedArgument -Value ([string]$arg))
    }
    $psi.Arguments = ($quoted -join ' ')
    if (-not [string]::IsNullOrWhiteSpace($WorkingDirectory)) {
        $psi.WorkingDirectory = $WorkingDirectory
    }
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = New-Object System.Text.UTF8Encoding($false)
    $psi.StandardErrorEncoding = New-Object System.Text.UTF8Encoding($false)
    $proc = [System.Diagnostics.Process]::Start($psi)
    if ($null -eq $proc) { throw ("无法启动进程：{0}" -f $FilePath) }
    try {
        $outTask = $proc.StandardOutput.ReadToEndAsync()
        $errTask = $proc.StandardError.ReadToEndAsync()
        $proc.WaitForExit()
        return [pscustomobject]@{
            ExitCode = [int]$proc.ExitCode
            StdOut = [string]$outTask.Result
            StdErr = [string]$errTask.Result
        }
    } finally {
        $proc.Dispose()
    }
}

function Resolve-HttpsMirrorPrefix {
    param([string]$Value, [string]$Label = 'OPENVTS_GITHUB_MIRROR')
    $text = ([string]$Value).Trim()
    if ([string]::IsNullOrWhiteSpace($text)) { return '' }
    if ($text -notmatch '://') { $text = 'https://' + $text }
    if ($text -match '[=\s\x00-\x1f]') {
        throw ("{0} 必须是不含空白、控制字符或 = 的 https:// 地址。" -f $Label)
    }
    try { $uri = [Uri]$text } catch {
        throw ("{0} 不是有效的 https:// 地址：{1}" -f $Label, $text)
    }
    if ($uri.Scheme -ne 'https' -or [string]::IsNullOrWhiteSpace($uri.Host)) {
        throw ("{0} 必须使用 https:// 地址：{1}" -f $Label, $text)
    }
    if (-not [string]::IsNullOrEmpty($uri.UserInfo)) {
        throw ("{0} 不能包含用户名或密码。" -f $Label)
    }
    if (-not $text.EndsWith('/')) { $text = $text + '/' }
    return $text
}

function Resolve-HttpsIndexUrl {
    param([string]$Value, [string]$Label = 'OPENVTS_PIP_INDEX')
    $text = ([string]$Value).Trim()
    if ([string]::IsNullOrWhiteSpace($text)) { return '' }
    if ($text -notmatch '://') { $text = 'https://' + $text }
    if ($text -match '[\s\x00-\x1f]') {
        throw ("{0} 必须是有效的 https:// 地址（不能包含空白或控制字符）。" -f $Label)
    }
    try { $uri = [Uri]$text } catch {
        throw ("{0} 不是有效的 https:// 地址：{1}" -f $Label, $text)
    }
    if ($uri.Scheme -ne 'https' -or [string]::IsNullOrWhiteSpace($uri.Host)) {
        throw ("{0} 必须使用 https:// 地址：{1}" -f $Label, $text)
    }
    return $text
}

function Get-MirrorMode {
    $value = ''
    if ($null -ne $env:OPENVTS_MIRROR_MODE) {
        $value = [string]$env:OPENVTS_MIRROR_MODE
    }
    $normalized = $value.Trim().ToLowerInvariant()
    if ($normalized -eq 'cn' -or $normalized -eq 'global' -or $normalized -eq 'auto') {
        return $normalized
    }
    return 'auto'
}

function Test-UrlReachable {
    param([string]$Url, [int]$TimeoutSec = 6)
    try {
        $response = Invoke-WebRequest -Uri $Url -Method Head -UseBasicParsing -TimeoutSec $TimeoutSec -ErrorAction Stop
        $code = [int]$response.StatusCode
        return ($code -ge 200 -and $code -lt 400)
    } catch {
        return $false
    }
}

function Get-OrderedCandidates {
    param(
        [string[]]$Official,
        [string[]]$China,
        [string]$Mode
    )
    if ($Mode -eq 'cn') {
        return @($China + $Official)
    }
    if ($Mode -eq 'global') {
        return @($Official + $China)
    }
    $officialOk = $false
    if ($Official.Count -gt 0) {
        $officialOk = Test-UrlReachable -Url $Official[0]
    }
    if ($officialOk) {
        return @($Official + $China)
    }
    return @($China + $Official)
}

function Invoke-StreamingDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][string]$Label,
        [int]$TimeoutSec = 180
    )
    $safeLabel = ([System.IO.Path]::GetFileName($Label) -replace '\s+', '_')
    if ([string]::IsNullOrWhiteSpace($safeLabel)) { $safeLabel = 'download.bin' }
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.Method = 'GET'
    $req.AllowAutoRedirect = $true
    $req.Timeout = [Math]::Max(15, $TimeoutSec) * 1000
    $req.ReadWriteTimeout = [Math]::Max(30, $TimeoutSec) * 1000
    $req.UserAgent = 'OpenVTS-Live-Installer/1.0'
    $resp = $null
    $respStream = $null
    $fileStream = $null
    try {
        $resp = [System.Net.HttpWebResponse]$req.GetResponse()
        $contentLen = [int64]$resp.ContentLength
        $totalBytes = if ($contentLen -gt 0) { $contentLen } else { [int64]0 }
        $respStream = $resp.GetResponseStream()
        $fileStream = New-Object System.IO.FileStream($Destination, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        $buffer = New-Object byte[] 65536
        $received = [int64]0
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $lastEmitMs = [int64]-1000
        while (($read = $respStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $fileStream.Write($buffer, 0, $read)
            $received += $read
            $elapsedMs = $sw.ElapsedMilliseconds
            if (($elapsedMs - $lastEmitMs) -ge 200) {
                $lastEmitMs = $elapsedMs
                $speedBps = if ($elapsedMs -gt 0) { [int64](($received * 1000.0) / $elapsedMs) } else { [int64]0 }
                $pct = if ($totalBytes -gt 0) { [int][Math]::Min(99, [Math]::Floor(($received * 100.0) / $totalBytes)) } else { 0 }
                Write-Host ("[DL] file={0} received={1} total={2} speed_bps={3} pct={4}" -f $safeLabel, $received, $totalBytes, $speedBps, $pct)
            }
        }
        $fileStream.Flush()
        $sw.Stop()
        $finalMs = [Math]::Max(1, $sw.ElapsedMilliseconds)
        $finalSpeed = [int64](($received * 1000.0) / $finalMs)
        $finalTotal = if ($totalBytes -gt 0) { $totalBytes } else { $received }
        Write-Host ("[DL] file={0} received={1} total={2} speed_bps={3} pct=100" -f $safeLabel, $received, $finalTotal, $finalSpeed)
        return $true
    } finally {
        if ($null -ne $fileStream) { $fileStream.Dispose() }
        if ($null -ne $respStream) { $respStream.Dispose() }
        if ($null -ne $resp) { $resp.Close() }
    }
}

function Invoke-DownloadWithFallback {
    param(
        [string[]]$Urls,
        [string]$Destination,
        [string]$Label,
        [int]$TimeoutSec = 120
    )
    foreach ($url in $Urls) {
        if ([string]::IsNullOrWhiteSpace($url)) { continue }
        $safeUrl = Get-RedactedText -Text $url
        $displayUrl = Get-OpenVtsSourceDisplay -Url $url
        Add-BootstrapActualSource -Url $url
        Write-Host "正在尝试下载 $Label：$safeUrl"
        Write-BootstrapLog ("stage={0} | Downloading {1} from {2}" -f $script:CurrentStage, $Label, $displayUrl)
        try {
            if (Test-Path -LiteralPath $Destination) {
                Remove-Item -LiteralPath $Destination -Force -ErrorAction SilentlyContinue
            }
            $null = Invoke-StreamingDownload -Url $url -Destination $Destination -Label $Label -TimeoutSec $TimeoutSec
            if ((Test-Path -LiteralPath $Destination) -and ((Get-Item -LiteralPath $Destination).Length -gt 1000)) {
                return $true
            }
            Write-Host '下载内容无效，正在尝试下一个镜像...'
            Write-BootstrapLog "Downloaded file too small from $displayUrl"
        } catch {
            Write-Host '该下载源不可用，正在尝试下一个镜像...'
            Write-BootstrapLog ("Download failed from {0}: {1}" -f $displayUrl, $_.Exception.Message)
        }
    }
    return $false
}

function Test-PortablePython {
    if (-not (Test-Path -LiteralPath $PythonExe)) { return $false }
    if (-not (Test-Path -LiteralPath $PythonwExe)) { return $false }
    try {
        $version = & $PythonExe -c "import sys; print('%d.%d.%d' % sys.version_info[:3])" 2>$null
        if ($LASTEXITCODE -ne 0) { return $false }
        return (([string]$version).Trim() -eq '3.11.9')
    } catch {
        return $false
    }
}

function Get-Sha256Hex {
    param([string]$Path)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $stream = [System.IO.File]::OpenRead($Path)
        try {
            $bytes = $sha.ComputeHash($stream)
        } finally {
            $stream.Dispose()
        }
    } finally {
        $sha.Dispose()
    }
    return ([System.BitConverter]::ToString($bytes) -replace '-', '').ToLowerInvariant()
}

function Test-ValidPythonZip {
    param([string]$ZipPath)
    if (-not (Test-Path -LiteralPath $ZipPath)) { return $false }
    try {
        $actual = Get-Sha256Hex -Path $ZipPath
    } catch {
        return $false
    }
    if ($actual -ne $PythonZipSha256) {
        Write-BootstrapLog ("Python zip SHA256 mismatch: expected {0}, got {1}" -f $PythonZipSha256, $actual)
        return $false
    }
    try {
        $archive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
        try {
            $present = @{}
            foreach ($entry in $archive.Entries) { $present[$entry.FullName] = $true }
            foreach ($name in $PythonCoreFiles) {
                if (-not $present.ContainsKey($name)) { return $false }
            }
            return $true
        } finally {
            $archive.Dispose()
        }
    } catch {
        return $false
    }
}

function Test-ExtractedPython {
    param([string]$Directory)
    foreach ($name in $PythonCoreFiles) {
        if (-not (Test-Path -LiteralPath (Join-Path $Directory $name))) { return $false }
    }
    return $true
}

function Install-PortablePython {
    $script:CurrentStage = '下载 Python 3.11.9 便携包'
    $mode = Get-MirrorMode
    $urls = @(Get-OrderedCandidates -Official $PythonOfficialUrls -China $PythonChinaUrls -Mode $mode)
    $zipPath = Join-Path $TempDir 'python-3.11.9-embed-amd64.zip'
    $downloaded = $false
    foreach ($url in $urls) {
        if ([string]::IsNullOrWhiteSpace($url)) { continue }
        $safeUrl = Get-RedactedText -Text $url
        $displayUrl = Get-OpenVtsSourceDisplay -Url $url
        Add-BootstrapActualSource -Url $url
        Write-Host "正在尝试下载 Python 3.11.9 便携包：$safeUrl"
        Write-BootstrapLog ("stage={0} | Downloading Python 3.11.9 from {1}" -f $script:CurrentStage, $displayUrl)
        try {
            if (Test-Path -LiteralPath $zipPath) {
                Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue
            }
            $null = Invoke-StreamingDownload -Url $url -Destination $zipPath -Label 'python-3.11.9-embed-amd64.zip' -TimeoutSec 180
            if (Test-ValidPythonZip -ZipPath $zipPath) {
                $downloaded = $true
                break
            }
            Write-Host '下载的便携包校验失败（ZIP/SHA256），正在尝试下一个镜像...'
            Write-BootstrapLog "Python zip validation failed for $displayUrl"
        } catch {
            Write-Host '该下载源不可用，正在尝试下一个镜像...'
            Write-BootstrapLog ("Download failed from {0}: {1}" -f $displayUrl, $_.Exception.Message)
        }
    }
    if (-not $downloaded) {
        throw '无法下载或校验 Python 3.11.9 便携包，请检查网络连接后重试。'
    }

    $script:CurrentStage = '解压 Python 便携包'
    if ($IsPackagedLayout) {
        $stageDir = Join-Path $PortableParent ('python.new.' + [Guid]::NewGuid().ToString('N'))
    } else {
        $stageDir = Join-Path $PortableParent ('python_embeded.new.' + [Guid]::NewGuid().ToString('N'))
    }
    $hadExisting = Test-Path -LiteralPath $PortableDir
    try {
        New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
        [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $stageDir)
        if (-not (Test-ExtractedPython -Directory $stageDir)) {
            throw '解压后的 Python 便携包缺少核心文件。'
        }
        if (Test-Path -LiteralPath $BackupDir) {
            Remove-Item -LiteralPath $BackupDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        if ($hadExisting) {
            Move-Item -LiteralPath $PortableDir -Destination $BackupDir
        }
        try {
            Move-Item -LiteralPath $stageDir -Destination $PortableDir
        } catch {
            if (Test-Path -LiteralPath $PortableDir) {
                Remove-Item -LiteralPath $PortableDir -Recurse -Force -ErrorAction SilentlyContinue
            }
            if ($hadExisting -and (Test-Path -LiteralPath $BackupDir)) {
                Move-Item -LiteralPath $BackupDir -Destination $PortableDir
                Write-BootstrapLog 'Restored python_embeded from backup after swap failure.'
            }
            throw
        }
        if (Test-Path -LiteralPath $BackupDir) {
            Remove-Item -LiteralPath $BackupDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        Write-BootstrapLog "Extracted portable Python 3.11.9 into $PortableDir"
    } finally {
        if (Test-Path -LiteralPath $stageDir) {
            Remove-Item -LiteralPath $stageDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Set-PortablePth {
    if (-not (Test-Path -LiteralPath $SitePackages)) {
        New-Item -ItemType Directory -Force -Path $SitePackages | Out-Null
    }
    $lines = @('python311.zip', '.', 'Lib\site-packages')
    if (-not [string]::IsNullOrEmpty($SrcRel)) {
        $lines += $SrcRel
    }
    $lines += 'import site'
    [System.IO.File]::WriteAllLines($PthFile, $lines, $Utf8NoBom)
}

function Test-PipAvailable {
    try {
        & $PythonExe -m pip --version *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Ensure-Pip {
    if (Test-PipAvailable) { return }
    $script:CurrentStage = '安装 pip'

    $mode = Get-MirrorMode
    $rawGithub = 'https://raw.githubusercontent.com/pypa/get-pip/main/public/get-pip.py'
    $officialUrls = @(
        'https://bootstrap.pypa.io/get-pip.py',
        $rawGithub
    )
    $chinaUrls = @('https://mirrors.aliyun.com/pypi/get-pip.py')

    $explicitPrefix = ''
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_GITHUB_MIRROR)) {
        $explicitPrefix = Resolve-HttpsMirrorPrefix -Value $env:OPENVTS_GITHUB_MIRROR -Label 'OPENVTS_GITHUB_MIRROR'
    }
    if (-not [string]::IsNullOrWhiteSpace($explicitPrefix)) {
        $chinaUrls += ($explicitPrefix + $rawGithub)
    } else {
        foreach ($prefix in @('https://gh-proxy.com/')) {
            $chinaUrls += ($prefix + $rawGithub)
        }
    }

    $getPipUrls = @()
    if (-not [string]::IsNullOrWhiteSpace($explicitPrefix)) {
        $getPipUrls += ($explicitPrefix + $rawGithub)
    }
    $getPipUrls += @(Get-OrderedCandidates -Official $officialUrls -China $chinaUrls -Mode $mode)
    $getPipUrls = @($getPipUrls | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -Unique)
    foreach ($candidate in $getPipUrls) { Add-BootstrapActualSource -Url $candidate }

    $getPipFile = Join-Path $TempDir 'get-pip.py'
    if (-not (Invoke-DownloadWithFallback -Urls $getPipUrls -Destination $getPipFile -Label 'get-pip.py' -TimeoutSec 90)) {
        throw '无法下载 get-pip.py，请检查网络连接后重试。'
    }
    try {
        $scriptText = [System.IO.File]::ReadAllText($getPipFile, $Utf8NoBom)
    } catch {
        throw '无法读取 get-pip.py，请检查网络连接后重试。'
    }
    if ($scriptText.Length -lt 50000 -or $scriptText.IndexOf('pip') -lt 0) {
        throw '下载的 get-pip.py 无效，请检查网络连接后重试。'
    }

    $officialIndexes = @('https://pypi.org/simple')
    $chinaIndexes = @(
        'https://pypi.tuna.tsinghua.edu.cn/simple',
        'https://mirrors.aliyun.com/pypi/simple/',
        'https://pypi.mirrors.ustc.edu.cn/simple/',
        'https://mirrors.cloud.tencent.com/pypi/simple/'
    )
    $indexes = @()
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_PIP_INDEX)) {
        $explicitIndex = Resolve-HttpsIndexUrl -Value $env:OPENVTS_PIP_INDEX -Label 'OPENVTS_PIP_INDEX'
        $indexes = @($explicitIndex)
    } else {
        $indexes = @(Get-OrderedCandidates -Official $officialIndexes -China $chinaIndexes -Mode $mode)
    }

    $installed = $false
    foreach ($index in $indexes) {
        $safeIndex = Get-RedactedText -Text $index
        $displayIndex = Get-OpenVtsSourceDisplay -Url $index
        Add-BootstrapActualSource -Url $index
        Write-Host "正在安装 pip（下载源：$safeIndex）..."
        Write-BootstrapLog ("stage={0} | Bootstrapping pip with index {1}" -f $script:CurrentStage, $displayIndex)
        try {
            & $PythonExe $getPipFile --no-warn-script-location --progress-bar off --index-url $index
            if ($LASTEXITCODE -eq 0 -and (Test-PipAvailable)) {
                $installed = $true
                break
            }
        } catch {
            Write-BootstrapLog ("pip bootstrap failed with {0}: {1}" -f $displayIndex, $_.Exception.Message)
        }
        Write-Host '该下载源不可用，正在尝试下一个镜像...'
    }
    if (-not $installed) {
        throw 'pip 安装失败，请检查网络连接后重试。'
    }
}

try {
    $selectedMirror = Get-MirrorMode
    Write-BootstrapLog ("start version={0} mirror_mode={1} ({2}) data_root={3} app_root={4}" -f (Get-OpenVtsAppVersion -DataRoot $DataRoot), $selectedMirror, (Get-OpenVtsMirrorLabel -Mode $selectedMirror), $DataRoot, $Root)
    $script:CurrentStage = '检查存储目录与空间'
    $needsPython = -not (Test-PortablePython)
    $requiredBytes = if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_STORAGE_REQUIRED_BYTES)) {
        [int64]$env:OPENVTS_STORAGE_REQUIRED_BYTES
    } elseif ($needsPython) {
        [int64](700MB)
    } else {
        [int64](256MB)
    }
    $StoragePaths = Initialize-OpenVtsStorage -DataRoot $DataRoot -RequiredBytes $requiredBytes -Purpose '准备便携版运行环境'
    $OpLock = Enter-OpenVtsStorageOperation -DataRoot $DataRoot -Kind 'voice_install' -Info 'portable'
    $TempDir = Join-Path $StoragePaths.TempDir ('openvts-bootstrap-' + [Guid]::NewGuid().ToString('N'))
    if (-not (Test-Path -LiteralPath $TempDir)) {
        New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
    }

    if (-not (Test-Path -LiteralPath $PortableDir) -and (Test-Path -LiteralPath $BackupDir)) {
        $script:CurrentStage = '恢复上次中断的 Python 环境'
        Move-Item -LiteralPath $BackupDir -Destination $PortableDir
        Write-BootstrapLog 'Restored python_embeded from .bak after interrupted swap.'
        $needsPython = -not (Test-PortablePython)
    }

    Write-Host '[1/4] 正在检查便携版 Python 运行环境...'
    $script:CurrentStage = '检查便携版 Python 运行环境'
    Write-BootstrapLog 'Step 1/4: checking portable Python runtime'

    Write-Host '[2/4] 正在下载/解压 Python 3.11.9 便携包（自动检测并切换大陆镜像）...'
    $script:CurrentStage = '下载 Python 3.11.9 便携包'
    if ($needsPython) {
        Install-PortablePython
        if (-not (Test-PortablePython)) {
            throw '便携版 Python 3.11.9 校验失败，请查看日志：data\logs\launch.log'
        }
    } else {
        Write-Host '检测到便携版 Python 3.11.9 已存在，跳过下载。'
        Write-BootstrapLog 'Existing portable Python 3.11.9 found; skipping download.'
    }

    Write-Host '[3/4] 正在配置便携环境与 pip（自动检测并切换大陆镜像）...'
    $script:CurrentStage = '配置便携 Python 与 pip'
    Set-PortablePth
    Ensure-Pip
    $AppDir = Split-Path -Parent $LaunchApp
    $BundledWheel = $null
    if (Test-Path -LiteralPath $AppDir) {
        $BundledWheel = Get-ChildItem -LiteralPath $AppDir -Filter 'openvts_live-*.whl' -ErrorAction SilentlyContinue | Select-Object -First 1
    }
    if ($BundledWheel) {
        $script:CurrentStage = '安装内置应用组件'
        $wheelSha = Get-Sha256Hex -Path $BundledWheel.FullName
        $wheelStampPath = Join-Path $PortableDir '.openvts_wheel_sha256'
        $existingWheelSha = ''
        if (Test-Path -LiteralPath $wheelStampPath -PathType Leaf) {
            try { $existingWheelSha = ([System.IO.File]::ReadAllText($wheelStampPath, $Utf8NoBom)).Trim() } catch { }
        }
        $wheelAlreadyReady = $false
        if (-not [string]::IsNullOrWhiteSpace($wheelSha) -and $existingWheelSha -eq $wheelSha) {
            try {
                & $PythonExe -c "import openvts_live" *> $null
                if ($LASTEXITCODE -eq 0) { $wheelAlreadyReady = $true }
            } catch { }
        }
        if ($wheelAlreadyReady) {
            Write-Host '内置应用组件已是最新版本，跳过重复安装。'
            Write-BootstrapLog ("Bundled wheel SHA-256 unchanged ({0}); skipping reinstall." -f $wheelSha)
        } else {
            Write-Host '正在写入内置应用组件...'
            $wheelResult = Invoke-BootstrapNativeCapture -FilePath $PythonExe -Arguments @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--progress-bar', 'off', '--no-index', '--no-deps', '--force-reinstall', $BundledWheel.FullName) -WorkingDirectory $Root
            foreach ($outLine in @($wheelResult.StdOut -split "`r?`n")) {
                if (-not [string]::IsNullOrWhiteSpace($outLine)) { Write-Host $outLine; Write-BootstrapLog ("[pip-wheel] {0}" -f $outLine) }
            }
            foreach ($errLine in @($wheelResult.StdErr -split "`r?`n")) {
                if (-not [string]::IsNullOrWhiteSpace($errLine)) { Write-Host $errLine; Write-BootstrapLog ("[pip-wheel:stderr] {0}" -f $errLine) }
            }
            if ($wheelResult.ExitCode -ne 0) {
                throw ('内置应用组件安装失败（退出码 {0}）。请查看日志：{1}' -f $wheelResult.ExitCode, $LogFile)
            }
            [System.IO.File]::WriteAllText($wheelStampPath, $wheelSha, $Utf8NoBom)
            Write-BootstrapLog ("Wrote wheel SHA-256 stamp: {0}" -f $wheelSha)
        }
    }
    Write-BootstrapLog 'Portable python311._pth configured and pip available.'

    Write-Host '[4/4] 正在检查并自动维护运行依赖...'
    $script:CurrentStage = '安装运行依赖与应用组件'
    Write-BootstrapLog 'Step 4/4: running launch_app.py --maintain'
    if (-not (Test-Path -LiteralPath $LaunchApp)) {
        throw '缺少 scripts\launch_app.py，无法继续安装运行依赖。'
    }
    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $maintainResult = Invoke-BootstrapNativeCapture -FilePath $PythonExe -Arguments @($LaunchApp, '--maintain', '--data-dir', $DataRoot) -WorkingDirectory $Root
    $maintainLines = @()
    foreach ($outLine in @($maintainResult.StdOut -split "`r?`n")) {
        if (-not [string]::IsNullOrWhiteSpace($outLine)) {
            $maintainLines += [string]$outLine
            Write-Host $outLine
            Write-BootstrapLog ("[maintain] {0}" -f $outLine)
        }
    }
    foreach ($errLine in @($maintainResult.StdErr -split "`r?`n")) {
        if (-not [string]::IsNullOrWhiteSpace($errLine)) {
            $maintainLines += [string]$errLine
            Write-Host $errLine
            Write-BootstrapLog ("[maintain:stderr] {0}" -f $errLine)
        }
    }
    if ($maintainResult.ExitCode -ne 0) {
        $detail = ''
        for ($index = $maintainLines.Count - 1; $index -ge 0; $index--) {
            $candidate = ([string]$maintainLines[$index]).Trim()
            if ($candidate -match '(失败|错误|异常|无法|No module named|ERROR|Traceback|Exception)') {
                $detail = $candidate
                break
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($detail)) {
            throw ('运行依赖安装/维护失败（退出码 {0}）：{1}。请查看日志：{2}' -f $maintainResult.ExitCode, (Get-OpenVtsRedactedLogText -Text $detail), $LogFile)
        }
        throw ('运行依赖安装/维护失败（退出码 {0}）。请查看日志：{1}' -f $maintainResult.ExitCode, $LogFile)
    }
    $script:CurrentStage = '运行环境自检'
    $probeResult = Invoke-BootstrapNativeCapture -FilePath $PythonExe -Arguments @($LaunchApp, '--probe-ready') -WorkingDirectory $Root
    if ($probeResult.ExitCode -ne 0) {
        if (-not [string]::IsNullOrWhiteSpace($probeResult.StdOut)) { Write-BootstrapLog ("[probe] {0}" -f $probeResult.StdOut.Trim()) }
        if (-not [string]::IsNullOrWhiteSpace($probeResult.StdErr)) { Write-BootstrapLog ("[probe:stderr] {0}" -f $probeResult.StdErr.Trim()) }
        throw ('运行环境自检未通过（退出码 {0}）。请查看日志：{1}' -f $probeResult.ExitCode, $LogFile)
    }
    Write-Host '便携版运行环境已就绪。'
    Write-BootstrapLog 'Portable runtime ready.'
    $script:CurrentStage = '清理安装缓存'
    try {
        & $PythonExe $LaunchApp --cleanup-install-caches --data-dir $DataRoot *> $null
    } catch { }
    $null = Clear-OpenVtsAppCache -DataRoot $DataRoot
} catch {
    $message = $_.Exception.Message
    $failedMirror = Get-MirrorMode
    $logSaved = Write-OpenVtsFailureLog -DataRoot $DataRoot -Component 'bootstrap' -Stage $script:CurrentStage -Message $message -MirrorMode $failedMirror -ExitCode 1 -ActualSources @($script:ActualSources)
    Write-Host ''
    Write-Host ("启动环境准备失败：{0}" -f $message)
    if ($logSaved) {
        Write-Host ("请查看日志：{0}" -f $LogFile)
    } else {
        Write-Host ("日志无法写入：{0}（{1}）。请检查目标目录是否只读或磁盘空间是否充足。" -f $LogFile, [string]$script:OpenVtsLastLogError)
    }
    exit 1
} finally {
    if (-not [string]::IsNullOrWhiteSpace($OpLock)) {
        Exit-OpenVtsStorageOperation -LockPath $OpLock
    }
    if (-not [string]::IsNullOrWhiteSpace($TempDir) -and (Test-Path -LiteralPath $TempDir)) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
