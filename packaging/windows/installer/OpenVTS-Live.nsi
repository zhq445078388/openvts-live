; OpenVTS-Live Windows Installer (NSIS v3.13, Unicode)
; Modeled after BugCode_taskkill.nsi. Compiled by scripts/build_windows_release.py, which passes:
;   /DVERSION=<x.y.z> /DVERSION_4=<x.y.z.0> /DSOURCE_DIR=<output>/OpenVTS-Live
;   /DOUTPUT_DIR=<output> /DICON_FILE=<ico> /DLICENSE_FILE=<LICENSE> /DCHANGELOG_FILE=<CHANGELOG.txt>

Unicode True
ManifestDPIAware true
RequestExecutionLevel user

!ifndef VERSION
  !define VERSION "0.7.8"
!endif
!ifndef VERSION_4
  !define VERSION_4 "0.7.8.0"
!endif
!ifndef SOURCE_DIR
  !define SOURCE_DIR "..\..\..\dist\OpenVTS-Live"
!endif
!ifndef OUTPUT_DIR
  !define OUTPUT_DIR "..\..\..\dist"
!endif
!ifndef ICON_FILE
  !define ICON_FILE "..\..\..\build\windows\openvts-live.ico"
!endif
!ifndef LICENSE_FILE
  !define LICENSE_FILE "..\..\..\LICENSE"
!endif
!ifndef CHANGELOG_FILE
  !define CHANGELOG_FILE "..\CHANGELOG.txt"
!endif

!define PRODUCT_NAME "NakaLive"
!define PRODUCT_TAGLINE "你的 AI 中之人"
!define PRODUCT_VERSION "${VERSION}"
!define PRODUCT_VERSION_4 "${VERSION_4}"
!define PRODUCT_PUBLISHER "NakaLive Contributors"
!define PRODUCT_WEB_SITE "https://github.com/OpenVTS-Live/OpenVTS-Live"
!define PRODUCT_EXE_NAME "NakaLive.exe"
!define PRODUCT_DIR_REGKEY "Software\Microsoft\Windows\CurrentVersion\App Paths\NakaLive.exe"
!define PRODUCT_UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\NakaLive"
; Legacy OpenVTS-Live entries are ONLY detected and uninstalled (preserving all data), never written.
!define LEGACY_EXE_NAME "OpenVTS-Live.exe"
!define LEGACY_DIR_REGKEY "Software\Microsoft\Windows\CurrentVersion\App Paths\OpenVTS-Live.exe"
!define LEGACY_UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenVTS-Live"
!define PRODUCT_UNINST_ROOT_KEY "HKCU"
!ifdef LITE_BUILD
  !define PRODUCT_OUTFILE "${PRODUCT_NAME}-Lite-Setup-${PRODUCT_VERSION}.exe"
!else
  !define PRODUCT_OUTFILE "${PRODUCT_NAME}-Setup-${PRODUCT_VERSION}.exe"
!endif

!include "FileFunc.nsh"
!include "LogicLib.nsh"
!include "nsDialogs.nsh"
!include "WinMessages.nsh"
!insertmacro GetParameters
!insertmacro GetParent
!insertmacro GetSize

CRCCheck "on"
SetCompressor /SOLID lzma

; MUI 2 classic wizard
!include "MUI2.nsh"

!define MUI_ABORTWARNING
!define MUI_ICON "${ICON_FILE}"
!define MUI_UNICON "${ICON_FILE}"

; 1) Welcome
!define MUI_WELCOMEPAGE_TITLE "欢迎安装 NakaLive"
!ifdef LITE_BUILD
  !define MUI_WELCOMEPAGE_TEXT "NakaLive —— 你的 AI 中之人，是一款接入 VTube Studio 的 AI 虚拟主播软件，集成大语言模型对话、多轨语音合成、本地记忆库、弹幕调度与动作控制。$\r$\n$\r$\n轻量在线安装版：安装包极小，首次启动将自动从国内镜像下载运行环境（只需一次）。$\r$\n$\r$\n本向导将把 NakaLive 安装到你的电脑中（默认安装到当前用户的本地目录，无需管理员权限）。若本机存在旧版安装，向导将在你确认后安全保留全部数据与模型并完成切换。$\r$\n$\r$\n点击「下一步」继续。"
!else
  !define MUI_WELCOMEPAGE_TEXT "NakaLive —— 你的 AI 中之人，是一款接入 VTube Studio 的 AI 虚拟主播软件，集成大语言模型对话、多轨语音合成、本地记忆库、弹幕调度与动作控制。$\r$\n$\r$\n本向导将把 NakaLive 安装到你的电脑中（默认安装到当前用户的本地目录，无需管理员权限）。若本机存在旧版安装，向导将在你确认后安全保留全部数据与模型并完成切换。$\r$\n$\r$\n点击「下一步」继续。"
!endif
!insertmacro MUI_PAGE_WELCOME

; 2) License (AGPL-3.0)
!insertmacro MUI_PAGE_LICENSE "${LICENSE_FILE}"

; 3) Changelog (embedded UTF-8 release notes)
Page custom ChangelogPageCreate ChangelogPageLeave

; 4) Install directory (remembers & locks the previous install location on upgrade)
!define MUI_PAGE_CUSTOMFUNCTION_SHOW DirectoryPageShow
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE DirectoryPageLeave
!insertmacro MUI_PAGE_DIRECTORY

; 5) Install progress
!insertmacro MUI_PAGE_INSTFILES

; 6) Finish
; Keep the Run checkbox label short and free of trailing explanations: MUI2 creates
; the checkbox at a fixed height (195u x 10u), so long parenthetical text wraps/clips.
!define MUI_FINISHPAGE_RUN "$INSTDIR\${PRODUCT_EXE_NAME}"
!define MUI_FINISHPAGE_RUN_TEXT "完成后运行 NakaLive"
!ifdef LITE_BUILD
  !define MUI_FINISHPAGE_TEXT "NakaLive 已安装完成。$\r$\n首次启动会自动准备运行环境，只需一次。"
!else
  !define MUI_FINISHPAGE_TEXT "NakaLive 已安装完成。$\r$\n点击「完成」关闭安装程序。"
!endif
!insertmacro MUI_PAGE_FINISH

; Uninstaller pages
!define MUI_UNCONFIRMPAGE_TEXT_TOP "确定要卸载 NakaLive 吗？$\r$\n可在下方选择是否同时删除已下载的模型和缓存；该选项默认不勾选，勾选后重新安装需重新下载，不影响人设、声线、录音与配置。"
!define MUI_PAGE_CUSTOMFUNCTION_SHOW un.UnConfirmPageShow
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE un.UnConfirmPageLeave
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

; Language file (SimpChinese is built into NSIS v3.13)
!insertmacro MUI_LANGUAGE "SimpChinese"

; ------ Exe file version info (MUST stay AFTER MUI_LANGUAGE, otherwise Chinese is garbled) ------
VIProductVersion "${PRODUCT_VERSION_4}"
VIAddVersionKey /LANG=${LANG_SimpChinese} "ProductName" "NakaLive 安装程序"
VIAddVersionKey /LANG=${LANG_SimpChinese} "Comments" "NakaLive — 你的 AI 中之人"
VIAddVersionKey /LANG=${LANG_SimpChinese} "CompanyName" "${PRODUCT_PUBLISHER}"
VIAddVersionKey /LANG=${LANG_SimpChinese} "LegalCopyright" "${PRODUCT_PUBLISHER} (c) 2026"
VIAddVersionKey /LANG=${LANG_SimpChinese} "FileDescription" "NakaLive 安装程序"
VIAddVersionKey /LANG=${LANG_SimpChinese} "FileVersion" "${PRODUCT_VERSION_4}"
VIAddVersionKey /LANG=${LANG_SimpChinese} "ProductVersion" "${PRODUCT_VERSION_4}"

Name "${PRODUCT_NAME}"
OutFile "${OUTPUT_DIR}\${PRODUCT_OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\NakaLive"
InstallDirRegKey HKCU "${PRODUCT_UNINST_KEY}" "InstallLocation"
ShowInstDetails show
ShowUnInstDetails show

; PowerShell cleanup script (UTF-16LE base64) used only when uninst.exe is locked (in-place _?= run):
;   $ErrorActionPreference = 'SilentlyContinue'; Start-Sleep -Milliseconds 1200; $d = $env:OPENVTS_INSTDIR;
;   if ($d) { Remove-Item -LiteralPath (Join-Path $d 'uninst.exe') -Force;
;             if ((Get-ChildItem -LiteralPath $d -Force | Measure-Object).Count -eq 0) { Remove-Item -LiteralPath $d -Force } }
!define OPENVTS_CLEANUP_PS_B64 "JABFAHIAcgBvAHIAQQBjAHQAaQBvAG4AUAByAGUAZgBlAHIAZQBuAGMAZQAgAD0AIAAnAFMAaQBsAGUAbgB0AGwAeQBDAG8AbgB0AGkAbgB1AGUAJwAKAFMAdABhAHIAdAAtAFMAbABlAGUAcAAgAC0ATQBpAGwAbABpAHMAZQBjAG8AbgBkAHMAIAAxADIAMAAwAAoAJABkACAAPQAgACQAZQBuAHYAOgBPAFAARQBOAFYAVABTAF8ASQBOAFMAVABEAEkAUgAKAGkAZgAgACgAJABkACkAIAB7AAoAIAAgACAAIABSAGUAbQBvAHYAZQAtAEkAdABlAG0AIAAtAEwAaQB0AGUAcgBhAGwAUABhAHQAaAAgACgASgBvAGkAbgAtAFAAYQB0AGgAIAAkAGQAIAAnAHUAbgBpAG4AcwB0AC4AZQB4AGUAJwApACAALQBGAG8AcgBjAGUACgAgACAAIAAgAGkAZgAgACgAKABHAGUAdAAtAEMAaABpAGwAZABJAHQAZQBtACAALQBMAGkAdABlAHIAYQBsAFAAYQB0AGgAIAAkAGQAIAAtAEYAbwByAGMAZQAgAHwAIABNAGUAYQBzAHUAcgBlAC0ATwBiAGoAZQBjAHQAKQAuAEMAbwB1AG4AdAAgAC0AZQBxACAAMAApACAAewAKACAAIAAgACAAIAAgACAAIABSAGUAbQBvAHYAZQAtAEkAdABlAG0AIAAtAEwAaQB0AGUAcgBhAGwAUABhAHQAaAAgACQAZAAgAC0ARgBvAHIAYwBlAAoAIAAgACAAIAB9AAoAfQAKAA=="

; ---------------------------------------------------------------------------
; Safe, install-dir-scoped process shutdown (invoked by install & uninstall)
; ---------------------------------------------------------------------------
!macro StopRunningOpenVTS suffix
  ; 1) Ask the installed runtime to shut down its verified single-instance process tree.
  ;    --shutdown-instance re-validates PID + executable path + creation time + cmdline.
  IfFileExists "$INSTDIR\runtime\python\python.exe" 0 ${suffix}_sweep
  IfFileExists "$INSTDIR\runtime\app\launch_app.py" 0 ${suffix}_sweep
  IfFileExists "$INSTDIR\data\runtime\instance.json" 0 ${suffix}_sweep
  nsExec::ExecToStack /TIMEOUT=8000 '"$INSTDIR\runtime\python\python.exe" "$INSTDIR\runtime\app\launch_app.py" --shutdown-instance --data-dir "$INSTDIR\data"'
  Pop $2
  Pop $3
  Sleep 100

${suffix}_sweep:
  ; 2) Terminate any remaining process launched from this install dir
  ;    (NakaLive.exe, OpenVTS-Live.exe or runtime\python\python*.exe), strictly scoped to $INSTDIR.
  ;    No global image-name kill; current PID (the uninstaller itself) is excluded.
  IfFileExists "$INSTDIR\${PRODUCT_EXE_NAME}" ${suffix}_run_sweep
  IfFileExists "$INSTDIR\${LEGACY_EXE_NAME}" ${suffix}_run_sweep
  IfFileExists "$INSTDIR\runtime\python\python.exe" ${suffix}_run_sweep
  Goto ${suffix}_sweep_done
${suffix}_run_sweep:
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_INSTDIR", t "$INSTDIR")'
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_PROC_NAME", t "${PRODUCT_EXE_NAME}")'
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_PROC_NAME", t "${LEGACY_EXE_NAME}")'
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_PY_PATTERN", t "python*.exe")'
  ; Win32_Process works across WOW64 bitness (NSIS is 32-bit; Get-Process .Path is empty for 64-bit targets).
  nsExec::ExecToStack /TIMEOUT=15000 '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "$$ErrorActionPreference = [System.Management.Automation.ActionPreference]::SilentlyContinue; $$p = $$env:OPENVTS_INSTDIR.TrimEnd([char[]](92,47)) + [IO.Path]::DirectorySeparatorChar; Get-CimInstance Win32_Process | Where-Object { $$_.ProcessId -ne $$PID -and $$_.ExecutablePath -and $$_.ExecutablePath.StartsWith($$p, [StringComparison]::OrdinalIgnoreCase) -and ($$_.Name -eq $$env:OPENVTS_PROC_NAME -or $$_.Name -eq $$env:OPENVTS_LEGACY_PROC_NAME -or $$_.Name -like $$env:OPENVTS_PY_PATTERN) } | ForEach-Object { Stop-Process -Id $$_.ProcessId -Force }"'
  Pop $2
  Pop $3
${suffix}_sweep_done:
!macroend

; ---------------------------------------------------------------------------
; Installer
; ---------------------------------------------------------------------------
Var IsUpgrade
Var PrevVersion
Var ExistingInstDir
Var PreservedDataDir
Var LegacyDataDir
Var MigrationNeeded
Var DataWasDeleted
Var LegacyFound
Var LegacyInstDir
Var LegacyUninstStr
Var LegacyVersion
Var LegacyHadData
Var LegacyUninstExit
Var LegacyCommitNeeded
Var LegacyUpgradeCompleted
Var InitialInstDir
Var ChangelogDialog
Var ChangelogEdit
Var UpgradeStageDir

!macro CheckLegacyOpenVtsCandidate suffix
  ${If} $LegacyFound == 0
    ${DoWhile} $0 != ""
      StrCpy $1 $0 1 -1
      ${If} $1 == "\"
      ${OrIf} $1 == "/"
        StrCpy $0 $0 -1
      ${Else}
        ${ExitDo}
      ${EndIf}
    ${Loop}
    StrLen $1 $0
    ${If} $1 > 3
      ; Require formal Uninstall registry entry with non-empty UninstallString & DisplayName
      ; (App Paths alone or an orphan uninst.exe is NEVER sufficient).
      ReadRegStr $LegacyVersion HKCU "${LEGACY_UNINST_KEY}" "DisplayVersion"
      ReadRegStr $LegacyUninstStr HKCU "${LEGACY_UNINST_KEY}" "UninstallString"
      ReadRegStr $2 HKCU "${LEGACY_UNINST_KEY}" "DisplayName"
      StrCpy $5 0
      StrCpy $6 $2 12
      ${If} $6 == "OpenVTS-Live"
        StrCpy $6 $2 1 12
        ${If} $6 == ""
        ${OrIf} $6 == " "
          StrCpy $5 1
        ${EndIf}
      ${EndIf}
      ${If} $LegacyUninstStr != ""
      ${AndIf} $5 == 1
        ; Require BOTH OpenVTS-Live.exe AND uninst.exe (reject orphan uninst.exe or reused paths)
        IfFileExists "$0\${LEGACY_EXE_NAME}" 0 ${suffix}_done
        IfFileExists "$0\uninst.exe" 0 ${suffix}_done
        ; Reject reparse points on dir, main exe, and uninst.exe
        System::Call 'kernel32::GetFileAttributesW(w "$0") i .r3'
        ${If} $3 == -1
          Goto ${suffix}_done
        ${EndIf}
        IntOp $4 $3 & 0x400
        ${If} $4 != 0
          Goto ${suffix}_done
        ${EndIf}
        System::Call 'kernel32::GetFileAttributesW(w "$0\${LEGACY_EXE_NAME}") i .r3'
        IntOp $4 $3 & 0x400
        ${If} $3 == -1
        ${OrIf} $4 != 0
          Goto ${suffix}_done
        ${EndIf}
        System::Call 'kernel32::GetFileAttributesW(w "$0\uninst.exe") i .r3'
        IntOp $4 $3 & 0x400
        ${If} $3 == -1
        ${OrIf} $4 != 0
          Goto ${suffix}_done
        ${EndIf}
        StrCpy $LegacyFound 1
        StrCpy $LegacyInstDir "$0"
        ${If} $LegacyVersion == ""
          StrCpy $LegacyVersion "旧版"
        ${EndIf}
      ${EndIf}
${suffix}_done:
    ${EndIf}
  ${EndIf}
!macroend

!macro CheckExistingInstallCandidate suffix
  ${If} $IsUpgrade == 0
    ; Trim trailing path separators
    ${DoWhile} $0 != ""
      StrCpy $1 $0 1 -1
      ${If} $1 == "\"
      ${OrIf} $1 == "/"
        StrCpy $0 $0 -1
      ${Else}
        ${ExitDo}
      ${EndIf}
    ${Loop}

    ; Accept only valid non-root install dirs containing NakaLive.exe or uninstaller
    StrLen $1 $0
    ${If} $1 > 3
      IfFileExists "$0\${PRODUCT_EXE_NAME}" ${suffix}_found
      IfFileExists "$0\uninst.exe" ${suffix}_found ${suffix}_done
${suffix}_found:
      StrCpy $IsUpgrade 1
      StrCpy $ExistingInstDir "$0"
      ; Default to the previous location, but preserve an explicit /D= target.
      ${If} $InitialInstDir == ""
      ${OrIf} $InitialInstDir == "$0"
      ${OrIf} $InitialInstDir == "$LOCALAPPDATA\Programs\NakaLive"
        StrCpy $INSTDIR "$0"
      ${Else}
        StrCpy $INSTDIR "$InitialInstDir"
      ${EndIf}
      ReadRegStr $PrevVersion HKCU "${PRODUCT_UNINST_KEY}" "DisplayVersion"
      ${If} $PrevVersion == ""
        StrCpy $PrevVersion "已安装版本"
      ${EndIf}
${suffix}_done:
    ${EndIf}
  ${EndIf}
!macroend

Function .onInit
  StrCpy $IsUpgrade 0
  StrCpy $PrevVersion ""
  StrCpy $ExistingInstDir ""
  StrCpy $LegacyFound 0
  StrCpy $LegacyInstDir ""
  StrCpy $LegacyUninstStr ""
  StrCpy $LegacyVersion ""
  StrCpy $LegacyHadData 0
  StrCpy $LegacyUpgradeCompleted 0
  StrCpy $InitialInstDir "$INSTDIR"
  StrCpy $PreservedDataDir ""
  StrCpy $LegacyDataDir ""
  StrCpy $MigrationNeeded 0
  ReadRegStr $PreservedDataDir HKCU "Software\OpenVTS-Live" "PreservedDataDir"

  ; 1) Detect existing NakaLive installation (same-brand upgrade / reinstall / Full<->Lite swap)
  ReadRegStr $0 HKCU "${PRODUCT_UNINST_KEY}" "InstallLocation"
  !insertmacro CheckExistingInstallCandidate ovts_cand_uninst

  ${If} $IsUpgrade == 0
    ReadRegStr $0 HKCU "${PRODUCT_DIR_REGKEY}" "Path"
    !insertmacro CheckExistingInstallCandidate ovts_cand_apppath
  ${EndIf}

  ${If} $IsUpgrade == 0
    ReadRegStr $1 HKCU "${PRODUCT_DIR_REGKEY}" ""
    ${If} $1 != ""
      ${GetParent} "$1" $0
    ${Else}
      StrCpy $0 ""
    ${EndIf}
    !insertmacro CheckExistingInstallCandidate ovts_cand_appdef
  ${EndIf}

  ; 2) Detect formal legacy OpenVTS-Live installation (ONLY for safe data-preserving uninstall-first)
  ReadRegStr $0 HKCU "${LEGACY_UNINST_KEY}" "InstallLocation"
  !insertmacro CheckLegacyOpenVtsCandidate leg_cand_uninst

  ${If} $LegacyFound == 0
    ReadRegStr $0 HKCU "${LEGACY_DIR_REGKEY}" "Path"
    !insertmacro CheckLegacyOpenVtsCandidate leg_cand_apppath
  ${EndIf}

  ${If} $LegacyFound == 0
    ReadRegStr $1 HKCU "${LEGACY_DIR_REGKEY}" ""
    ${If} $1 != ""
      ${GetParent} "$1" $0
    ${Else}
      StrCpy $0 ""
    ${EndIf}
    !insertmacro CheckLegacyOpenVtsCandidate leg_cand_appdef
  ${EndIf}
FunctionEnd

Function ChangelogPageCreate
  ; Restore Next button text when navigating back from the upgrade Directory page
  GetDlgItem $0 $HWNDPARENT 1
  SendMessage $0 ${WM_SETTEXT} 0 "STR:下一步(&N) >"

  !insertmacro MUI_HEADER_TEXT "更新日志" "查看 NakaLive ${PRODUCT_VERSION} 及历史版本的更新内容"

  nsDialogs::Create 1018
  Pop $ChangelogDialog
  ${If} $ChangelogDialog == error
    Abort
  ${EndIf}

  nsDialogs::CreateControl EDIT \
    ${DEFAULT_STYLES}|${WS_VSCROLL}|${ES_MULTILINE}|${ES_AUTOVSCROLL}|${ES_READONLY} \
    ${WS_EX_WINDOWEDGE}|${WS_EX_CLIENTEDGE} \
    0 0 100% 100% ""
  Pop $ChangelogEdit

  ; Embed and load UTF-8 CHANGELOG.txt into the multiline read-only Edit control
  ; via Win32 MultiByteToWideChar(CP_UTF8=65001) + WM_SETTEXT (no 1024-char limit, zero garbling).
  InitPluginsDir
  File /oname=$PLUGINSDIR\changelog.txt "${CHANGELOG_FILE}"

  System::Call 'kernel32::CreateFileW(w "$PLUGINSDIR\changelog.txt", i 0x80000000, i 1, p 0, i 3, i 0x80, p 0) p .r1'
  ${If} $1 != -1
    System::Call 'kernel32::GetFileSize(p r1, p 0) i .r2'
    ${If} $2 > 0
      System::Alloc $2
      Pop $3
      System::Call 'kernel32::ReadFile(p r1, p r3, i r2, *i .r4, p 0) i .r5'
      ${If} $5 != 0
      ${AndIf} $4 > 0
        StrCpy $6 $3
        StrCpy $7 $4
        ${If} $4 >= 3
          System::Call '*$3(&i1 .r8, &i1 .r9, &i1 .r0)'
          IntOp $8 $8 & 0xFF
          IntOp $9 $9 & 0xFF
          IntOp $0 $0 & 0xFF
          ${If} $8 == 239
          ${AndIf} $9 == 187
          ${AndIf} $0 == 191
            IntOp $6 $3 + 3
            IntOp $7 $4 - 3
          ${EndIf}
        ${EndIf}
        System::Call 'kernel32::MultiByteToWideChar(i 65001, i 0, p r6, i r7, p 0, i 0) i .r8'
        ${If} $8 > 0
          IntOp $9 $8 + 1
          IntOp $9 $9 * 2
          System::Alloc $9
          Pop $0
          System::Call 'kernel32::MultiByteToWideChar(i 65001, i 0, p r6, i r7, p r0, i r8) i .r5'
          ; Lift Windows default Edit text limit (EM_SETLIMITTEXT=0x00C5) before WM_SETTEXT
          SendMessage $ChangelogEdit ${EM_SETLIMITTEXT} 262144 0
          SendMessage $ChangelogEdit ${WM_SETTEXT} 0 $0
          System::Free $0
        ${EndIf}
      ${EndIf}
      System::Free $3
    ${EndIf}
    System::Call 'kernel32::CloseHandle(p r1)'
  ${EndIf}

  ; Keep caret at the top so the latest release is visible immediately
  SendMessage $ChangelogEdit ${EM_SETSEL} 0 0
  nsDialogs::Show
FunctionEnd

Function ChangelogPageLeave
FunctionEnd

Function DirectoryPageShow
  ${If} $IsUpgrade == 1
    ${If} $PrevVersion == "${PRODUCT_VERSION}"
      SendMessage $mui.DirectoryPage.Text ${WM_SETTEXT} 0 "STR:检测到已安装旧版（$PrevVersion），本次将更新至 NakaLive ${PRODUCT_VERSION}。$\r$\n可直接使用原目录升级，也可选择新的安装目录完成换盘；原目录不会被递归清理，新目录首次启动会只读导入旧配置、素材与模型。"
    ${Else}
      SendMessage $mui.DirectoryPage.Text ${WM_SETTEXT} 0 "STR:检测到已安装旧版（$PrevVersion），本次将升级至 NakaLive ${PRODUCT_VERSION}。$\r$\n可直接使用原目录升级，也可选择新的安装目录完成换盘；原目录不会被递归清理，新目录首次启动会只读导入旧配置、素材与模型。"
    ${EndIf}

    ; Change action button from 安装(&I) to 升级(&U)
    GetDlgItem $0 $HWNDPARENT 1
    SendMessage $0 ${WM_SETTEXT} 0 "STR:升级(&U)"
  ${EndIf}
FunctionEnd

Function DirectoryPageLeave
FunctionEnd

Function CheckInstallPathNoReparse
  ; Reject the target and every existing ancestor that is a symlink/junction before
  ; staging or merging any files, so writes cannot be redirected outside the target.
  StrCpy $0 "$INSTDIR"
  ${DoWhile} $0 != ""
    System::Call 'kernel32::GetFileAttributesW(w "$0") i .r1'
    ${If} $1 != -1
      IntOp $2 $1 & 0x400
      ${If} $2 != 0
        MessageBox MB_ICONSTOP|MB_OK "安装路径或其上级包含符号链接或目录联接点，已停止安装以防止越界写入：$\r$\n$0" /SD IDOK
        SetErrorLevel 2
        Quit
      ${EndIf}
    ${EndIf}
    ${GetParent} "$0" $3
    ${If} $3 == ""
    ${OrIf} $3 == $0
      ${ExitDo}
    ${EndIf}
    StrCpy $0 $3
  ${Loop}
FunctionEnd

!macro OpenVtsUpgradePayload
  CreateDirectory "$INSTDIR"
  GetTempFileName $R7 "$INSTDIR"
  Delete "$R7"
  StrCpy $UpgradeStageDir "$R7.ovtsstage"
  CreateDirectory "$UpgradeStageDir"
  SetOverwrite ifdiff
  SetOutPath "$UpgradeStageDir\runtime"
  File /r "${SOURCE_DIR}\runtime\*"
  SetOutPath "$UpgradeStageDir\skills"
  File /r "${SOURCE_DIR}\skills\*"
  SetOutPath "$UpgradeStageDir"
  File "${SOURCE_DIR}\${PRODUCT_EXE_NAME}"
  SetOutPath "$INSTDIR"
  InitPluginsDir
  Delete "$PLUGINSDIR\ovts_upgrade_backup.flag"
  StrCpy $R8 1
  StrCpy $R9 ""
  IfFileExists "$UpgradeStageDir\runtime\app\storage_common.ps1" ovts_upgrade_helper_ok
    RMDir /r "$UpgradeStageDir"
    MessageBox MB_ICONSTOP|MB_OK "升级包缺少文件合并组件，已停止安装；原安装目录未被改动。" /SD IDOK
    Abort
  ovts_upgrade_helper_ok:
  nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$UpgradeStageDir\runtime\app\storage_common.ps1" -UpgradeMergeInstallRoot "$INSTDIR" -UpgradeMergeSourceRoot "$UpgradeStageDir" -UpgradeMergeFlagFile "$PLUGINSDIR\ovts_upgrade_backup.flag"'
  Pop $R8
  Pop $R9
  RMDir /r "$UpgradeStageDir"
  ${If} $R8 != 0
    MessageBox MB_ICONSTOP|MB_OK "升级文件合并失败（代码 $R8），已停止安装；原安装目录未被递归清空，失败日志与（如有）冲突备份保留在 data\runtime\upgrade-backups，请查看其中 upgrade-error.log（含失败路径）；如存在 RESTORE.txt，请按其说明恢复后重试。" /SD IDOK
    Abort
  ${EndIf}
  IfFileExists "$PLUGINSDIR\ovts_upgrade_backup.flag" 0 ovts_upgrade_backup_done
    DetailPrint "用户修改或冲突文件已备份：$INSTDIR\data\runtime\upgrade-backups"
    MessageBox MB_ICONINFORMATION|MB_OK "升级完成。检测到同名冲突或用户修改/自定义文件，原文件已安全备份到：$\r$\n$INSTDIR\data\runtime\upgrade-backups\$\r$\n请查看其中最新目录的 RESTORE.txt 了解恢复方法。" /SD IDOK
    Delete "$PLUGINSDIR\ovts_upgrade_backup.flag"
  ovts_upgrade_backup_done:
!macroend

Function .onVerifyInstDir
  ; Reject drive roots / too-short paths (e.g. C:\ or C:\).
  StrLen $0 $INSTDIR
  ${If} $0 <= 3
    Abort
  ${EndIf}
FunctionEnd

Section "MainSection" SEC01
  SetShellVarContext current
  StrLen $0 $INSTDIR
  ${If} $0 <= 3
    Abort
  ${EndIf}
  Call CheckInstallPathNoReparse

  ; Step 0: ALWAYS check and recover any pending interrupted legacy upgrade transaction
  ; BEFORE legacy detection, stopping any process, or running any install/upgrade merge!
  ; Uses independent persistent index (%LOCALAPPDATA%\NakaLive\pending_legacy_upgrade.json)
  ; plus fallback scan of parent($INSTDIR) and %LOCALAPPDATA%\Programs.
  ; NO /TIMEOUT= so an active rollback/recovery child process is NEVER killed mid-flight.
  InitPluginsDir
  File /oname=$PLUGINSDIR\storage_common.ps1 "${SOURCE_DIR}\runtime\app\storage_common.ps1"
  StrCpy $LegacyCommitNeeded 0
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "$INSTDIR")'
  nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\storage_common.ps1" -UninstallLegacyRecoverOnly'
  Pop $LegacyUninstExit
  Pop $R9
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "")'
  ${If} $LegacyUninstExit == 20
    MessageBox MB_ICONINFORMATION|MB_OK "检测到上次旧版升级中断，已完整恢复旧版程序与全部数据并校验 SHA-256。$\r$\n$\r$\n$R9$\r$\n$\r$\n请重新运行安装程序继续升级。" /SD IDOK
    SetErrorLevel 2
    Abort
  ${ElseIf} $LegacyUninstExit != 0
    MessageBox MB_ICONSTOP|MB_OK "检测到未决或异常的旧版升级事务（代码 $LegacyUninstExit），已安全停止以避免覆盖或丢失数据：$\r$\n$R9" /SD IDOK
    SetErrorLevel 2
    Abort
  ${EndIf}

  ; Common preflight guard (fresh install, legacy upgrade, NakaLive upgrade, same-version reinstall):
  ; Reject a third-party/foreign uninst.exe in $INSTDIR BEFORE stopping ANY process,
  ; uninstalling legacy, or overwriting files!
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "$INSTDIR")'
  ${If} $LegacyFound == 1
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "$LegacyInstDir")'
  ${Else}
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
  ${EndIf}
  nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\storage_common.ps1" -UninstallLegacyVerifyTargetUninstallerOnly'
  Pop $LegacyUninstExit
  Pop $R9
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "")'
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
  ${If} $LegacyUninstExit != 0
    MessageBox MB_ICONSTOP|MB_OK "目标安装目录预检未通过（代码 $LegacyUninstExit）：$\r$\n$R9$\r$\n$\r$\n未停止任何程序且未改动旧安装或任何文件。" /SD IDOK
    SetErrorLevel 2
    Abort
  ${EndIf}

  ; Common shortcut ownership preflight (fresh install, legacy upgrade, NakaLive upgrade, same-version reinstall):
  ; Reject parent junctions, invalid/symlinked shortcuts, foreign targets, or custom arguments on
  ; Desktop & Start Menu (main/manage/uninstall) for BOTH NakaLive and legacy OpenVTS-Live BEFORE
  ; stopping ANY process, uninstalling legacy, or overwriting/deleting ANY shortcut!
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "$INSTDIR")'
  ${If} $IsUpgrade == 1
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_EXISTING_DIR", t "$ExistingInstDir")'
  ${Else}
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_EXISTING_DIR", t "")'
  ${EndIf}
  ${If} $LegacyFound == 1
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "$LegacyInstDir")'
  ${Else}
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
  ${EndIf}
  nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\storage_common.ps1" -UninstallLegacyVerifyShortcutsOnly'
  Pop $LegacyUninstExit
  Pop $R9
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "")'
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_EXISTING_DIR", t "")'
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
  ${If} $LegacyUninstExit != 0
    MessageBox MB_ICONSTOP|MB_OK "快捷方式归属预检未通过（代码 $LegacyUninstExit）：$\r$\n$R9$\r$\n$\r$\n未停止任何程序、未卸载旧版且未改动任何快捷方式。" /SD IDOK
    SetErrorLevel 2
    Abort
  ${EndIf}

  ; Uninstall-first confirmation MUST happen BEFORE stopping ANY process or modifying ANY file.
  ${If} $LegacyFound == 1
    ${IfNot} ${Silent}
      MessageBox MB_ICONQUESTION|MB_YESNO|MB_DEFBUTTON2 "检测到已安装旧版 OpenVTS-Live（$LegacyVersion），安装 NakaLive 前将先卸载旧程序。$\r$\n$\r$\n所有配置、人设、声线、记忆库、模型、下载分片与未知自定义文件都会被完整保护并保留（不会删除 $LegacyInstDir\data）。$\r$\n$\r$\n是否继续？" IDYES ovts_leg_confirmed
        SetErrorLevel 1
        MessageBox MB_ICONINFORMATION|MB_OK "已取消安装，旧版 OpenVTS-Live 与所有数据未被改动。" /SD IDOK
        Quit
ovts_leg_confirmed:
    ${EndIf}

    ; Stage & verify new payload FIRST into an independent temp dir before stopping processes or uninstalling legacy!
    CreateDirectory "$INSTDIR"
    GetTempFileName $R7 "$INSTDIR"
    Delete "$R7"
    StrCpy $UpgradeStageDir "$R7.ovtsstage"
    CreateDirectory "$UpgradeStageDir"
    SetOverwrite ifdiff
    SetOutPath "$UpgradeStageDir\runtime"
    File /r "${SOURCE_DIR}\runtime\*"
    SetOutPath "$UpgradeStageDir\skills"
    File /r "${SOURCE_DIR}\skills\*"
    SetOutPath "$UpgradeStageDir"
    File "${SOURCE_DIR}\${PRODUCT_EXE_NAME}"
    SetOutPath "$INSTDIR"

    IfFileExists "$UpgradeStageDir\runtime\app\storage_common.ps1" 0 ovts_leg_stage_bad
    IfFileExists "$UpgradeStageDir\runtime\app\release_manifest.json" 0 ovts_leg_stage_bad
    IfFileExists "$UpgradeStageDir\${PRODUCT_EXE_NAME}" ovts_leg_stage_ok
ovts_leg_stage_bad:
    RMDir /r "$UpgradeStageDir"
    MessageBox MB_ICONSTOP|MB_OK "新版载荷准备不完整，已停止安装；旧版 OpenVTS-Live 与所有数据未被改动。" /SD IDOK
    SetErrorLevel 2
    Abort
ovts_leg_stage_ok:

    ; Strictly verify legacy identity (incl. uninst.exe own identity) BEFORE shutting down any process (no timeout kill)
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "$LegacyInstDir")'
    ; 通过寄存器传原始带引号卸载命令，避免内联引号被 System 解析为空串
    Push $0
    Push $1
    StrCpy $0 $LegacyUninstStr
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_UNINST_STR", t r0) i .r1'
    ${If} $1 == 0
      Pop $1
      Pop $0
      System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
      System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_UNINST_STR", t "")'
      RMDir /r "$UpgradeStageDir"
      MessageBox MB_ICONSTOP|MB_OK "旧版身份校验准备失败：无法写入旧版卸载命令环境变量，已中止安装，未停止任何程序且未改动旧安装或数据。" /SD IDOK
      SetErrorLevel 2
      Abort
    ${EndIf}
    Pop $1
    Pop $0
    nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$UpgradeStageDir\runtime\app\storage_common.ps1" -UninstallLegacyVerifyIdentityOnly'
    Pop $LegacyUninstExit
    Pop $R9
    ${If} $LegacyUninstExit != 0
      System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
      System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_UNINST_STR", t "")'
      RMDir /r "$UpgradeStageDir"
      MessageBox MB_ICONSTOP|MB_OK "旧版身份校验未通过（代码 $LegacyUninstExit）：$\r$\n$R9$\r$\n$\r$\n已中止安装，未停止任何程序且未改动旧安装或数据。" /SD IDOK
      SetErrorLevel 2
      Abort
    ${EndIf}

    ; Now user confirmed AND identity passed -> gracefully stop running instances before transaction
    IfFileExists "$LegacyInstDir\runtime\python\python.exe" 0 ovts_leg_skip_graceful
    IfFileExists "$LegacyInstDir\runtime\app\launch_app.py" 0 ovts_leg_skip_graceful
    IfFileExists "$LegacyInstDir\data\runtime\instance.json" 0 ovts_leg_skip_graceful
      nsExec::ExecToStack /TIMEOUT=8000 '"$LegacyInstDir\runtime\python\python.exe" "$LegacyInstDir\runtime\app\launch_app.py" --shutdown-instance --data-dir "$LegacyInstDir\data"'
      Pop $2
      Pop $3
      Sleep 200
ovts_leg_skip_graceful:
    !insertmacro StopRunningOpenVTS leg_install
    ${If} $IsUpgrade == 1
    ${AndIf} $ExistingInstDir != $INSTDIR
      StrCpy $R9 $INSTDIR
      StrCpy $INSTDIR $ExistingInstDir
      !insertmacro StopRunningOpenVTS leg_install_old
      StrCpy $INSTDIR $R9
    ${EndIf}

    ; Run atomic uninstall + SHA-256 restore + new payload merge (DEFER COMMIT until after
    ; new uninst.exe, registry keys, and shortcuts are written & verified!).
    ; NO /TIMEOUT= so an active uninstaller or rollback is NEVER killed mid-flight!
    InitPluginsDir
    Delete "$PLUGINSDIR\ovts_upgrade_backup.flag"
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "$INSTDIR")'
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_STAGE_DIR", t "$UpgradeStageDir")'
    nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$UpgradeStageDir\runtime\app\storage_common.ps1" -UpgradeMergeFlagFile "$PLUGINSDIR\ovts_upgrade_backup.flag" -UninstallLegacyBackupShortcuts -UninstallLegacyDeferCommit'
    Pop $LegacyUninstExit
    Pop $R9
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_UNINST_STR", t "")'
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_STAGE_DIR", t "")'
    RMDir /r "$UpgradeStageDir"
    ${If} $LegacyUninstExit != 0
      System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "")'
      MessageBox MB_ICONSTOP|MB_OK "旧版卸载或新版合并未完成（代码 $LegacyUninstExit）：$\r$\n$R9$\r$\n$\r$\n已中止安装 NakaLive。请按上述提示核查恢复状态后再重试。" /SD IDOK
      SetErrorLevel 2
      Abort
    ${EndIf}
    StrCpy $LegacyCommitNeeded 1
  ${Else}
    ; Non-legacy path (fresh NakaLive install or same-brand NakaLive upgrade/reinstall)
    !insertmacro StopRunningOpenVTS nonleg_install
    ${If} $IsUpgrade == 1
    ${AndIf} $ExistingInstDir != $INSTDIR
      StrCpy $R9 $INSTDIR
      StrCpy $INSTDIR $ExistingInstDir
      !insertmacro StopRunningOpenVTS nonleg_install_old
      StrCpy $INSTDIR $R9
    ${EndIf}
    !insertmacro OpenVtsUpgradePayload
  ${EndIf}

  ; Remove ONLY ownership-verified legacy OpenVTS-Live and old NakaLive shortcuts
  ; (re-checked right before recreating; NEVER blind-delete foreign/custom/invalid links!).
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "$INSTDIR")'
  ${If} $IsUpgrade == 1
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_EXISTING_DIR", t "$ExistingInstDir")'
  ${Else}
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_EXISTING_DIR", t "")'
  ${EndIf}
  ${If} $LegacyFound == 1
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "$LegacyInstDir")'
  ${Else}
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
  ${EndIf}
  nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\storage_common.ps1" -UninstallRemoveOwnedShortcutsForInstall'
  Pop $R8
  Pop $R9
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_EXISTING_DIR", t "")'
  ${If} $R8 != 0
    ${If} $LegacyCommitNeeded == 1
      Goto ovts_leg_commit_fail
    ${EndIf}
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "")'
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
    MessageBox MB_ICONSTOP|MB_OK "快捷方式清理遇到异源或异常项（代码 $R8），已安全停止且未删除无关快捷方式：$\r$\n$R9" /SD IDOK
    SetErrorLevel 2
    Abort
  ${EndIf}
  ${If} $LegacyCommitNeeded == 0
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "")'
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
  ${EndIf}

  SetOutPath "$INSTDIR"

  CreateDirectory "$INSTDIR\data"
  SetOutPath "$INSTDIR"

  ; Shortcuts (NakaLive single identity)
  ClearErrors
  CreateDirectory "$SMPROGRAMS\NakaLive"
  CreateShortCut "$SMPROGRAMS\NakaLive\NakaLive.lnk" "$INSTDIR\${PRODUCT_EXE_NAME}"
  CreateShortCut "$SMPROGRAMS\NakaLive\NakaLive 更新与环境管理.lnk" "$INSTDIR\${PRODUCT_EXE_NAME}" "--manage"
  CreateShortCut "$SMPROGRAMS\NakaLive\卸载 NakaLive.lnk" "$INSTDIR\uninst.exe"
  CreateShortCut "$DESKTOP\NakaLive.lnk" "$INSTDIR\${PRODUCT_EXE_NAME}"

  ; Uninstaller
  WriteUninstaller "$INSTDIR\uninst.exe"

  ; HKCU App Paths + Uninstall entry (NakaLive single identity)
  WriteRegStr HKCU "${PRODUCT_DIR_REGKEY}" "" "$INSTDIR\${PRODUCT_EXE_NAME}"
  WriteRegStr HKCU "${PRODUCT_DIR_REGKEY}" "Path" "$INSTDIR"

  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "DisplayName" "${PRODUCT_NAME} ${PRODUCT_VERSION}"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "DisplayVersion" "${PRODUCT_VERSION}"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "Publisher" "${PRODUCT_PUBLISHER}"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "DisplayIcon" "$INSTDIR\${PRODUCT_EXE_NAME},0"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "URLInfoAbout" "${PRODUCT_WEB_SITE}"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "UninstallString" '"$INSTDIR\uninst.exe"'
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "QuietUninstallString" '"$INSTDIR\uninst.exe" /S'
  WriteRegDWORD HKCU "${PRODUCT_UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${PRODUCT_UNINST_KEY}" "NoRepair" 1

  ; Late commit point: write & read-back verify migration handoff AND verify new exe,
  ; uninstaller, shortcuts, and registry entries ALL succeeded BEFORE committing the
  ; legacy upgrade transaction and deleting backups!
  ${If} $LegacyCommitNeeded == 1
    IfErrors ovts_leg_commit_fail
    IfFileExists "$INSTDIR\${PRODUCT_EXE_NAME}" 0 ovts_leg_commit_fail
    IfFileExists "$INSTDIR\uninst.exe" 0 ovts_leg_commit_fail
    IfFileExists "$SMPROGRAMS\NakaLive\NakaLive.lnk" 0 ovts_leg_commit_fail
    IfFileExists "$DESKTOP\NakaLive.lnk" 0 ovts_leg_commit_fail
    ReadRegStr $1 HKCU "${PRODUCT_UNINST_KEY}" "DisplayName"
    ReadRegStr $2 HKCU "${PRODUCT_UNINST_KEY}" "UninstallString"
    ${If} $1 == ""
    ${OrIf} $2 == ""
      Goto ovts_leg_commit_fail
    ${EndIf}
    ; Write & read-back verify legacy migration handoff BEFORE commit destroys backups!
    ${If} $LegacyInstDir != $INSTDIR
      IfFileExists "$LegacyInstDir\data\*.*" 0 ovts_leg_handoff_ready
        ClearErrors
        CreateDirectory "$INSTDIR\data\runtime"
        WriteINIStr "$INSTDIR\data\runtime\installer_handoff.ini" "handoff" "previous_install_dir" "$LegacyInstDir"
        WriteINIStr "$INSTDIR\data\runtime\installer_handoff.ini" "handoff" "previous_data_dir" "$LegacyInstDir\data"
        WriteINIStr "$INSTDIR\data\runtime\installer_handoff.ini" "handoff" "preserved_data_dir" "$LegacyInstDir\data"
        WriteINIStr "$INSTDIR\data\runtime\installer_handoff.ini" "handoff" "from_version" "$LegacyVersion"
        WriteRegStr HKCU "Software\OpenVTS-Live" "PreservedDataDir" "$LegacyInstDir\data"
        WriteRegStr HKCU "Software\OpenVTS-Live" "PreviousInstallDir" "$LegacyInstDir"
        IfErrors ovts_leg_commit_fail
        ReadINIStr $3 "$INSTDIR\data\runtime\installer_handoff.ini" "handoff" "previous_data_dir"
        ReadINIStr $4 "$INSTDIR\data\runtime\installer_handoff.ini" "handoff" "preserved_data_dir"
        ReadRegStr $5 HKCU "Software\OpenVTS-Live" "PreservedDataDir"
        ${If} $3 != "$LegacyInstDir\data"
        ${OrIf} $4 != "$LegacyInstDir\data"
        ${OrIf} $5 != "$LegacyInstDir\data"
          Goto ovts_leg_commit_fail
        ${EndIf}
        StrCpy $LegacyHadData 1
        StrCpy $LegacyDataDir "$LegacyInstDir\data"
        StrCpy $MigrationNeeded 1
    ${EndIf}
ovts_leg_handoff_ready:
    nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\storage_common.ps1" -UninstallLegacyCommitPending -UninstallLegacyRequireHandoff'
    Pop $LegacyUninstExit
    Pop $R9
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "")'
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
    ${If} $LegacyUninstExit != 0
      MessageBox MB_ICONSTOP|MB_OK "新版提交确认失败（代码 $LegacyUninstExit）：$\r$\n$R9$\r$\n$\r$\n回滚备份已保留，请重新运行安装程序恢复。" /SD IDOK
      SetErrorLevel 2
      Abort
    ${EndIf}
    DeleteRegKey HKCU "${LEGACY_DIR_REGKEY}"
    ${If} $LegacyHadData == 0
      Delete "$INSTDIR\data\runtime\installer_handoff.ini"
    ${EndIf}
    StrCpy $LegacyUpgradeCompleted 1
    Goto ovts_leg_commit_done
ovts_leg_commit_fail:
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "$LegacyInstDir")'
    nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\storage_common.ps1" -UninstallLegacyRecoverOnly'
    Pop $LegacyUninstExit
    Pop $R9
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "")'
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")'
    MessageBox MB_ICONSTOP|MB_OK "写入新版卸载器、注册项、快捷方式或迁移交接文件失败，已尝试自动回滚旧版程序与数据并撤销新建入口：$\r$\n$R9" /SD IDOK
    SetErrorLevel 2
    Abort
ovts_leg_commit_done:
    StrCpy $LegacyCommitNeeded 0
  ${EndIf}

  ; Record a read-only migration handoff when moving to another install directory
  ; or reinstalling after a data-preserving uninstall.  NEVER fall through to generic
  ; default-path inference after a completed legacy uninstall-first upgrade!
  ${If} $LegacyUpgradeCompleted == 0
  StrCpy $MigrationNeeded 0
  StrCpy $LegacyDataDir ""
  ${If} $IsUpgrade == 1
    ${If} $ExistingInstDir != $INSTDIR
      StrCpy $LegacyDataDir "$ExistingInstDir\data"
      StrCpy $MigrationNeeded 1
    ${EndIf}
  ${Else}
    ReadRegStr $PreservedDataDir HKCU "Software\OpenVTS-Live" "PreservedDataDir"
    ${If} $PreservedDataDir != ""
    ${AndIf} $PreservedDataDir != "$INSTDIR\data"
      StrLen $2 $PreservedDataDir
      ${If} $2 > 3
        IfFileExists "$PreservedDataDir\*.*" 0 ovts_preserved_missing
        StrCpy $LegacyDataDir "$PreservedDataDir"
        StrCpy $MigrationNeeded 1
ovts_preserved_missing:
      ${EndIf}
    ${EndIf}
  ${EndIf}
  ${If} $MigrationNeeded == 0
  ${AndIf} $IsUpgrade == 0
    StrCpy $3 "$LOCALAPPDATA\Programs\OpenVTS-Live\data"
    ${If} $3 != "$INSTDIR\data"
      IfFileExists "$3\config.yaml" 0 ovts_default_old_data_missing
      StrCpy $LegacyDataDir "$3"
      StrCpy $MigrationNeeded 1
ovts_default_old_data_missing:
    ${EndIf}
  ${EndIf}
  ${If} $MigrationNeeded == 0
  ${AndIf} $IsUpgrade == 0
    StrCpy $3 "$LOCALAPPDATA\Programs\NakaLive\data"
    ${If} $3 != "$INSTDIR\data"
      IfFileExists "$3\config.yaml" 0 naka_default_old_data_missing
      StrCpy $LegacyDataDir "$3"
      StrCpy $MigrationNeeded 1
naka_default_old_data_missing:
    ${EndIf}
  ${EndIf}
  ${If} $MigrationNeeded == 1
  ${AndIf} $LegacyDataDir != ""
    CreateDirectory "$INSTDIR\data\runtime"
    WriteINIStr "$INSTDIR\data\runtime\installer_handoff.ini" "handoff" "previous_install_dir" "$ExistingInstDir"
    WriteINIStr "$INSTDIR\data\runtime\installer_handoff.ini" "handoff" "previous_data_dir" "$LegacyDataDir"
    WriteINIStr "$INSTDIR\data\runtime\installer_handoff.ini" "handoff" "preserved_data_dir" "$LegacyDataDir"
    WriteINIStr "$INSTDIR\data\runtime\installer_handoff.ini" "handoff" "from_version" "$PrevVersion"
    WriteRegStr HKCU "Software\OpenVTS-Live" "PreviousInstallDir" "$ExistingInstDir"
    WriteRegStr HKCU "Software\OpenVTS-Live" "PreservedDataDir" "$LegacyDataDir"
  ${Else}
    Delete "$INSTDIR\data\runtime\installer_handoff.ini"
  ${EndIf}
  ${EndIf}

!ifdef LITE_BUILD
  ; After first-run setup runtime\python can contain 10k+ files; GetSize opens each one
  ; (very slow with real-time AV), so a Lite upgrade keeps the previous EstimatedSize.
  IfFileExists "$INSTDIR\runtime\python\python.exe" ovts_est_size_done 0
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  IntFmt $0 "0x%08X" $0
  WriteRegDWORD HKCU "${PRODUCT_UNINST_KEY}" "EstimatedSize" "$0"
  Goto ovts_est_size_done
ovts_est_size_done:
!else
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  IntFmt $0 "0x%08X" $0
  WriteRegDWORD HKCU "${PRODUCT_UNINST_KEY}" "EstimatedSize" "$0"
!endif
SectionEnd

; ---------------------------------------------------------------------------
; Uninstaller helpers & sections
; ---------------------------------------------------------------------------
Var DeleteUserData
Var DeleteModelsFlag
Var DeleteDownloadedModels
Var DeleteModelsCheckHandle

Function un.ParseDeleteUserData
  ; Exact command-line tokens: /DELETEUSERDATA and /DELETEDOWNLOADEDMODELS.
  Push $R4
  Push $R5
  Push $R6
  Push $R7
  Push $R8
  Push $R9
  ${GetParameters} $R9
  StrCpy $DeleteUserData 0
  StrCpy $DeleteModelsFlag 0

  un_du_trim:
    StrCpy $R7 $R9 1
    StrCmp $R7 " " un_du_trim_next
    StrCmp $R7 "$\t" un_du_trim_next
    Goto un_du_loop
  un_du_trim_next:
    StrCpy $R9 $R9 "" 1
    Goto un_du_trim

  un_du_loop:
    StrLen $R6 $R9
    StrCmp $R6 0 un_du_done
    StrCpy $R5 0
  un_du_scan:
    IntCmp $R5 $R6 un_du_scan_end
    StrCpy $R7 $R9 1 $R5
    StrCmp $R7 " " un_du_scan_end
    StrCmp $R7 "$\t" un_du_scan_end
    IntOp $R5 $R5 + 1
    Goto un_du_scan
  un_du_scan_end:
    StrCpy $R4 $R9 $R5
    StrCmp $R4 "/DELETEUSERDATA" un_du_found
    StrCmp $R4 "/DELETEDOWNLOADEDMODELS" un_du_models_found
    Goto un_du_next
  un_du_models_found:
    StrCpy $DeleteModelsFlag 1
    Goto un_du_next
  un_du_found:
    StrCpy $DeleteUserData 1
  un_du_next:
    IntOp $R5 $R5 + 1
    StrCpy $R9 $R9 "" $R5
    Goto un_du_loop
  un_du_done:
  Pop $R9
  Pop $R8
  Pop $R7
  Pop $R6
  Pop $R5
  Pop $R4
FunctionEnd

Function un.onInit
  StrCpy $DeleteModelsCheckHandle 0
  Call un.ParseDeleteUserData
FunctionEnd

Function un.onUninstSuccess
  HideWindow
  ${IfNot} ${Silent}
    MessageBox MB_ICONINFORMATION|MB_OK "NakaLive 已成功卸载。"
  ${EndIf}
FunctionEnd

Function un.ScheduleSelfCleanupIfLocked
  ; When invoked in-place via explicit _?= (e.g. uninst.exe /S _?=<dir>), Windows keeps
  ; the running uninst.exe locked. Launch a detached hidden PowerShell one-liner (it inherits
  ; $INSTDIR via the Unicode-safe environment, no cmd.exe quoting or %VAR% expansion) that
  ; waits for us to exit, removes uninst.exe via -LiteralPath, and removes $INSTDIR only if empty.
  IfFileExists "$INSTDIR\uninst.exe" 0 un_self_cleanup_done
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_INSTDIR", t "$INSTDIR")'
  Exec '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -EncodedCommand ${OPENVTS_CLEANUP_PS_B64}'
un_self_cleanup_done:
FunctionEnd

Function un.UnConfirmPageShow
  ; Add a default-unchecked checkbox to the confirmation page.  It is deliberately
  ; separate from the existing personal-data deletion prompt and silent installs
  ; never set $DeleteModelsFlag unless /DELETEDOWNLOADEDMODELS is explicitly passed.
  ${If} $DeleteModelsCheckHandle == 0
    System::Call 'user32::CreateWindowExW(i 0, w "BUTTON", w "同时删除已下载的模型和缓存（勾选后重新安装需重新下载；不影响人设、声线、录音与配置）", i 0x50012003, i 18, i 132, i 270, i 54, p $mui.UnConfirmPage, p 0, p 0, p 0) p .r0'
    StrCpy $DeleteModelsCheckHandle $0
    ${If} $DeleteModelsCheckHandle != 0
      System::Call 'user32::SendMessageW(p $DeleteModelsCheckHandle, i 0x00F1, p 0, p 0)'
    ${EndIf}
  ${EndIf}
FunctionEnd

Function un.UnConfirmPageLeave
  ; Read the checkbox while the confirmation page and its child controls still exist.
  ; The Uninstall section runs after NSIS destroys the page, so reading there is invalid.
  ${If} $DeleteModelsCheckHandle != 0
    System::Call 'user32::SendMessageW(p $DeleteModelsCheckHandle, i 0x00F0, p 0, p 0) p .r0'
    StrCpy $DeleteModelsFlag 0
    ${If} $0 == 1
      StrCpy $DeleteModelsFlag 1
    ${EndIf}
  ${EndIf}
FunctionEnd

Function un.CleanupDownloadedModels
  ; Runs BEFORE runtime/ is removed.  The installed Python helper is preferred; when
  ; runtime/python was never installed (e.g. Lite never launched) the copy of
  ; storage_common.ps1 in runtime/app performs the same allowlisted cleanup safely.
  StrCpy $R8 1
  StrCpy $R9 ""
  IfFileExists "$INSTDIR\runtime\python\python.exe" un_cdm_py_exe
  Goto un_cdm_try_ps
un_cdm_py_exe:
  IfFileExists "$INSTDIR\runtime\app\launch_app.py" un_cdm_run_py
  Goto un_cdm_try_ps
un_cdm_run_py:
  nsExec::ExecToStack /TIMEOUT=180000 '"$INSTDIR\runtime\python\python.exe" "$INSTDIR\runtime\app\launch_app.py" --uninstall-clean-downloads --data-dir "$INSTDIR\data"'
  Pop $R8
  Pop $R9
  ${If} $R8 == 0
  ${OrIf} $R8 == 3
    Goto un_cdm_done
  ${EndIf}
  ; Runtime helper failed or could not run safely: fall back to the allowlisted
  ; PowerShell helper in runtime/app before runtime/ is removed.
  Goto un_cdm_try_ps
un_cdm_try_ps:
  IfFileExists "$INSTDIR\runtime\app\storage_common.ps1" un_cdm_run_ps
  StrCpy $R8 2
  StrCpy $R9 "未找到可用的卸载清理组件，已安全跳过并保留模型与缓存。"
  Goto un_cdm_done
un_cdm_run_ps:
  nsExec::ExecToStack /TIMEOUT=180000 '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$INSTDIR\runtime\app\storage_common.ps1" -UninstallCleanupDataRoot "$INSTDIR\data"'
  Pop $R8
  Pop $R9
un_cdm_done:
  DetailPrint "模型/缓存清理结果（代码 $R8）：$R9"
FunctionEnd

Section Uninstall
  SetShellVarContext current
  ; Refuse drive roots / too-short paths and non-OpenVTS directories before any RMDir /r.
  StrLen $0 $INSTDIR
  ${If} $0 <= 3
    Abort
  ${EndIf}
  IfFileExists "$INSTDIR\${PRODUCT_EXE_NAME}" un_inst_sanity_ok
  IfFileExists "$INSTDIR\${LEGACY_EXE_NAME}" un_inst_sanity_ok
  IfFileExists "$INSTDIR\uninst.exe" un_inst_sanity_ok un_inst_abort
un_inst_abort:
  Abort
un_inst_sanity_ok:
  !insertmacro StopRunningOpenVTS un
  StrCpy $DataWasDeleted 0
  StrCpy $DeleteDownloadedModels 0
  ${If} $DeleteModelsFlag == 1
    StrCpy $DeleteDownloadedModels 1
  ${EndIf}

  ; Decide whether to delete personal data BEFORE removing program files.
  ; Default is to KEEP data (interactive MB_DEFBUTTON2 = No; silent = keep unless /DELETEUSERDATA).
  ${If} $DeleteUserData == 1
    RMDir /r "$INSTDIR\data"
    StrCpy $DataWasDeleted 1
  ${ElseIfNot} ${Silent}
    FindFirst $0 $1 "$INSTDIR\data\*"
  un_data_find_loop:
    StrCmp $1 "" un_data_empty
    StrCmp $1 "." un_data_find_next
    StrCmp $1 ".." un_data_find_next
    FindClose $0
    Goto un_data_prompt
  un_data_find_next:
    FindNext $0 $1
    Goto un_data_find_loop
  un_data_empty:
    FindClose $0
    Goto un_data_prompt_done
  un_data_prompt:
    MessageBox MB_ICONQUESTION|MB_YESNO|MB_DEFBUTTON2 "是否同时删除全部个人数据目录（人设、声线、记忆库及其中所有文件，包括模型与缓存）？$\r$\n$\r$\n选择「否」将保留以下文件夹，方便日后重新安装时继续使用：$\r$\n$INSTDIR\data" IDNO un_data_prompt_done
    RMDir /r "$INSTDIR\data"
    StrCpy $DataWasDeleted 1
  un_data_prompt_done:
  ${EndIf}

  ; Optional downloaded-model/cache cleanup runs while runtime/ is still available.
  ; Unchecked by default, silent default keeps models, and this never removes user data.
  ${If} $DeleteDownloadedModels == 1
    ${If} $DataWasDeleted == 1
      StrCpy $R8 0
      StrCpy $R9 "个人数据目录已整体删除，其中的已下载模型和缓存也已移除。"
    ${Else}
      Call un.CleanupDownloadedModels
    ${EndIf}
    ${If} $R8 == 0
      MessageBox MB_ICONINFORMATION|MB_OK "已清理已下载的模型和应用缓存；用户录音、人设、配置、外部及共享缓存已保留。" /SD IDOK
    ${ElseIf} $R8 == 3
      MessageBox MB_ICONINFORMATION|MB_OK "未发现本安装可清理的已下载模型或应用缓存。" /SD IDOK
    ${ElseIf} $R8 == 2
      MessageBox MB_ICONEXCLAMATION|MB_OK "未能清理已下载的模型和缓存，已安全跳过并保留所有文件（可能缺少运行时、存在链接或任务占用）。$R9" /SD IDOK
    ${Else}
      MessageBox MB_ICONEXCLAMATION|MB_OK "部分已下载的模型或缓存未能清理，已保留剩余文件，请手动检查数据目录。$R9" /SD IDOK
    ${EndIf}
  ${EndIf}

  ; Remember preserved data for a later reinstall on another drive; never scan or
  ; delete any other directory automatically.
  ${If} $DataWasDeleted == 1
    DeleteRegValue HKCU "Software\OpenVTS-Live" "PreservedDataDir"
    DeleteRegValue HKCU "Software\OpenVTS-Live" "PreviousInstallDir"
  ${Else}
    IfFileExists "$INSTDIR\data\*.*" 0 un_data_ptr_done
    WriteRegStr HKCU "Software\OpenVTS-Live" "PreservedDataDir" "$INSTDIR\data"
    WriteRegStr HKCU "Software\OpenVTS-Live" "PreviousInstallDir" "$INSTDIR"
un_data_ptr_done:
  ${EndIf}

  ; Remove ONLY ownership-verified NakaLive shortcuts belonging to $INSTDIR
  ; (NEVER blind-delete foreign, custom-argument, invalid, or legacy OpenVTS-Live links!).
  IfFileExists "$INSTDIR\runtime\app\storage_common.ps1" un_sc_helper un_sc_done
  un_sc_helper:
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "$INSTDIR")'
    nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$INSTDIR\runtime\app\storage_common.ps1" -UninstallRemoveOwnedShortcuts'
    Pop $R8
    Pop $R9
    System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "")'
    DetailPrint "快捷方式清理结果（代码 $R8）：$R9"
  un_sc_done:

  ; Remove only manifest-verified program files; preserve user-modified/unknown files
  ; and never recursively delete runtime/skills or traverse junctions.
  StrCpy $R8 1
  StrCpy $R9 ""
  IfFileExists "$INSTDIR\runtime\app\storage_common.ps1" un_prog_helper
    StrCpy $R8 3
    Goto un_prog_helper_done
  un_prog_helper:
    nsExec::ExecToStack /TIMEOUT=300000 '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$INSTDIR\runtime\app\storage_common.ps1" -UninstallRemoveProgramRoot "$INSTDIR"'
    Pop $R8
    Pop $R9
  un_prog_helper_done:
    DetailPrint "程序文件清理结果（代码 $R8）：$R9"
  ; Remove only NakaLive exe + uninstaller (legacy uninstall handled pre-install)
  Delete "$INSTDIR\${PRODUCT_EXE_NAME}"
  Delete "$INSTDIR\uninst.exe"
  ${If} $R8 == 3
    MessageBox MB_ICONINFORMATION|MB_OK "已卸载程序入口；旧版缺少逐文件清单或检测到用户新增/修改文件，已保留 runtime/skills 中的非官方/修改文件：$\r$\n$INSTDIR" /SD IDOK
  ${ElseIf} $R8 != 0
    MessageBox MB_ICONEXCLAMATION|MB_OK "程序文件清理未完全成功（代码 $R8），已保留 runtime/skills 中的剩余文件：$\r$\n$INSTDIR" /SD IDOK
  ${EndIf}

  ; Remove HKCU registry entries (NakaLive single identity)
  DeleteRegKey HKCU "${PRODUCT_UNINST_KEY}"
  DeleteRegKey HKCU "${PRODUCT_DIR_REGKEY}"

  ; Only removes $INSTDIR when it is empty (preserved data/ is never harmed)
  RMDir "$INSTDIR"

  Call un.ScheduleSelfCleanupIfLocked

  SetAutoClose true
SectionEnd

