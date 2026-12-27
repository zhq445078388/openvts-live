; OpenVTS-Live Windows Installer (NSIS v3.13, Unicode)
; Modeled after BugCode_taskkill.nsi. Compiled by scripts/build_windows_release.py, which passes:
;   /DVERSION=<x.y.z> /DVERSION_4=<x.y.z.0> /DSOURCE_DIR=<output>/OpenVTS-Live
;   /DOUTPUT_DIR=<output> /DICON_FILE=<ico> /DLICENSE_FILE=<LICENSE> /DCHANGELOG_FILE=<CHANGELOG.txt>

Unicode True
ManifestDPIAware true
RequestExecutionLevel user

!ifndef VERSION
  !define VERSION "0.7.3"
!endif
!ifndef VERSION_4
  !define VERSION_4 "0.7.3.0"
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

!define PRODUCT_NAME "OpenVTS-Live"
!define PRODUCT_VERSION "${VERSION}"
!define PRODUCT_VERSION_4 "${VERSION_4}"
!define PRODUCT_PUBLISHER "OpenVTS-Live Contributors"
!define PRODUCT_WEB_SITE "https://github.com/OpenVTS-Live/OpenVTS-Live"
!define PRODUCT_EXE_NAME "OpenVTS-Live.exe"
!define PRODUCT_DIR_REGKEY "Software\Microsoft\Windows\CurrentVersion\App Paths\OpenVTS-Live.exe"
!define PRODUCT_UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenVTS-Live"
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
!define MUI_WELCOMEPAGE_TITLE "欢迎安装 OpenVTS-Live"
!ifdef LITE_BUILD
  !define MUI_WELCOMEPAGE_TEXT "OpenVTS-Live 是一款 100% 纯 CPU、本地优先的 AI 虚拟主播运行时，集成大语言模型对话、多轨语音合成、本地记忆库、弹幕调度与 VTube Studio 动作控制。$\r$\n$\r$\n轻量在线安装版：安装包极小，首次启动将自动从国内镜像下载运行环境（只需一次）。$\r$\n$\r$\n本向导将把 OpenVTS-Live 安装到你的电脑中（默认安装到当前用户的本地目录，无需管理员权限）。$\r$\n$\r$\n点击「下一步」继续。"
!else
  !define MUI_WELCOMEPAGE_TEXT "OpenVTS-Live 是一款 100% 纯 CPU、本地优先的 AI 虚拟主播运行时，集成大语言模型对话、多轨语音合成、本地记忆库、弹幕调度与 VTube Studio 动作控制。$\r$\n$\r$\n本向导将把 OpenVTS-Live 安装到你的电脑中（默认安装到当前用户的本地目录，无需管理员权限）。$\r$\n$\r$\n点击「下一步」继续。"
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
!define MUI_FINISHPAGE_RUN_TEXT "完成后运行 OpenVTS-Live"
!ifdef LITE_BUILD
  !define MUI_FINISHPAGE_TEXT "OpenVTS-Live 已安装完成。$\r$\n首次启动会自动准备运行环境，只需一次。"
!else
  !define MUI_FINISHPAGE_TEXT "OpenVTS-Live 已安装完成。$\r$\n点击「完成」关闭安装程序。"
!endif
!insertmacro MUI_PAGE_FINISH

; Uninstaller pages
!define MUI_UNCONFIRMPAGE_TEXT_TOP "确定要卸载 OpenVTS-Live 吗？$\r$\n可在下方选择是否同时删除已下载的模型和缓存；该选项默认不勾选，勾选后重新安装需重新下载，不影响人设、声线、录音与配置。"
!define MUI_PAGE_CUSTOMFUNCTION_SHOW un.UnConfirmPageShow
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE un.UnConfirmPageLeave
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

; Language file (SimpChinese is built into NSIS v3.13)
!insertmacro MUI_LANGUAGE "SimpChinese"

; ------ Exe file version info (MUST stay AFTER MUI_LANGUAGE, otherwise Chinese is garbled) ------
VIProductVersion "${PRODUCT_VERSION_4}"
VIAddVersionKey /LANG=${LANG_SimpChinese} "ProductName" "OpenVTS-Live 安装程序"
VIAddVersionKey /LANG=${LANG_SimpChinese} "Comments" "OpenVTS-Live 安装程序"
VIAddVersionKey /LANG=${LANG_SimpChinese} "CompanyName" "${PRODUCT_PUBLISHER}"
VIAddVersionKey /LANG=${LANG_SimpChinese} "LegalCopyright" "${PRODUCT_PUBLISHER} (c) 2026"
VIAddVersionKey /LANG=${LANG_SimpChinese} "FileDescription" "OpenVTS-Live 安装程序"
VIAddVersionKey /LANG=${LANG_SimpChinese} "FileVersion" "${PRODUCT_VERSION_4}"
VIAddVersionKey /LANG=${LANG_SimpChinese} "ProductVersion" "${PRODUCT_VERSION_4}"

Name "${PRODUCT_NAME}"
OutFile "${OUTPUT_DIR}\${PRODUCT_OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\OpenVTS-Live"
InstallDirRegKey HKCU "${PRODUCT_DIR_REGKEY}" ""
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
  ;    (OpenVTS-Live.exe or runtime\python\python*.exe), strictly scoped to $INSTDIR.
  ;    No global image-name kill; current PID (the uninstaller itself) is excluded.
  IfFileExists "$INSTDIR\OpenVTS-Live.exe" ${suffix}_run_sweep
  IfFileExists "$INSTDIR\runtime\python\python.exe" ${suffix}_run_sweep
  Goto ${suffix}_sweep_done
${suffix}_run_sweep:
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_INSTDIR", t "$INSTDIR")'
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_PROC_NAME", t "OpenVTS-Live.exe")'
  System::Call 'kernel32::SetEnvironmentVariable(t "OPENVTS_PY_PATTERN", t "python*.exe")'
  ; Win32_Process works across WOW64 bitness (NSIS is 32-bit; Get-Process .Path is empty for 64-bit targets).
  nsExec::ExecToStack /TIMEOUT=15000 '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "$$ErrorActionPreference = [System.Management.Automation.ActionPreference]::SilentlyContinue; $$p = $$env:OPENVTS_INSTDIR.TrimEnd([char[]](92,47)) + [IO.Path]::DirectorySeparatorChar; Get-CimInstance Win32_Process | Where-Object { $$_.ProcessId -ne $$PID -and $$_.ExecutablePath -and $$_.ExecutablePath.StartsWith($$p, [StringComparison]::OrdinalIgnoreCase) -and ($$_.Name -eq $$env:OPENVTS_PROC_NAME -or $$_.Name -like $$env:OPENVTS_PY_PATTERN) } | ForEach-Object { Stop-Process -Id $$_.ProcessId -Force }"'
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
Var InitialInstDir
Var ChangelogDialog
Var ChangelogEdit
Var UpgradeStageDir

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

    ; Accept only valid non-root install dirs containing the app exe or uninstaller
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
      ${OrIf} $InitialInstDir == "$LOCALAPPDATA\Programs\OpenVTS-Live"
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
  StrCpy $InitialInstDir "$INSTDIR"
  StrCpy $PreservedDataDir ""
  StrCpy $LegacyDataDir ""
  StrCpy $MigrationNeeded 0
  ReadRegStr $PreservedDataDir HKCU "Software\OpenVTS-Live" "PreservedDataDir"

  ; Validate candidates in order so a stale InstallLocation falls through to App Paths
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
FunctionEnd

Function ChangelogPageCreate
  ; Restore Next button text when navigating back from the upgrade Directory page
  GetDlgItem $0 $HWNDPARENT 1
  SendMessage $0 ${WM_SETTEXT} 0 "STR:下一步(&N) >"

  !insertmacro MUI_HEADER_TEXT "更新日志" "查看 OpenVTS-Live ${PRODUCT_VERSION} 及历史版本的更新内容"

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
      SendMessage $mui.DirectoryPage.Text ${WM_SETTEXT} 0 "STR:检测到已安装 OpenVTS-Live（$PrevVersion），本次将更新至 ${PRODUCT_VERSION}。$\r$\n可直接使用原目录升级，也可选择新的安装目录完成换盘；原目录不会被递归清理，新目录首次启动会只读导入旧配置、素材与模型。"
    ${Else}
      SendMessage $mui.DirectoryPage.Text ${WM_SETTEXT} 0 "STR:检测到已安装 OpenVTS-Live（$PrevVersion），本次将升级至 ${PRODUCT_VERSION}。$\r$\n可直接使用原目录升级，也可选择新的安装目录完成换盘；原目录不会被递归清理，新目录首次启动会只读导入旧配置、素材与模型。"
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
  File "${SOURCE_DIR}\OpenVTS-Live.exe"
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
  nsExec::ExecToStack /TIMEOUT=900000 '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$UpgradeStageDir\runtime\app\storage_common.ps1" -UpgradeMergeInstallRoot "$INSTDIR" -UpgradeMergeSourceRoot "$UpgradeStageDir" -UpgradeMergeFlagFile "$PLUGINSDIR\ovts_upgrade_backup.flag"'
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
  !insertmacro StopRunningOpenVTS install
  ${If} $IsUpgrade == 1
  ${AndIf} $ExistingInstDir != $INSTDIR
    StrCpy $R9 $INSTDIR
    StrCpy $INSTDIR $ExistingInstDir
    !insertmacro StopRunningOpenVTS install_old
    StrCpy $INSTDIR $R9
  ${EndIf}

  ; Remove legacy shortcuts
  Delete "$DESKTOP\OpenVTS-Live.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\OpenVTS-Live.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\OpenVTS-Live 更新与环境管理.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\卸载 OpenVTS-Live.lnk"
  RMDir "$SMPROGRAMS\OpenVTS-Live"

  ; Merge the new payload without recursively deleting runtime/skills.  The helper
  ; backs up user-modified/conflicting files and removes only manifest-verified stale
  ; official files and stale bundled wheels.  $INSTDIR\data is never bulk-deleted.
  !insertmacro OpenVtsUpgradePayload
  SetOutPath "$INSTDIR"

  CreateDirectory "$INSTDIR\data"
  SetOutPath "$INSTDIR"

  ; Shortcuts
  CreateDirectory "$SMPROGRAMS\OpenVTS-Live"
  CreateShortCut "$SMPROGRAMS\OpenVTS-Live\OpenVTS-Live.lnk" "$INSTDIR\OpenVTS-Live.exe"
  CreateShortCut "$SMPROGRAMS\OpenVTS-Live\OpenVTS-Live 更新与环境管理.lnk" "$INSTDIR\OpenVTS-Live.exe" "--manage"
  CreateShortCut "$SMPROGRAMS\OpenVTS-Live\卸载 OpenVTS-Live.lnk" "$INSTDIR\uninst.exe"
  CreateShortCut "$DESKTOP\OpenVTS-Live.lnk" "$INSTDIR\OpenVTS-Live.exe"

  ; Uninstaller
  WriteUninstaller "$INSTDIR\uninst.exe"

  ; HKCU App Paths + Uninstall registry entries
  WriteRegStr HKCU "${PRODUCT_DIR_REGKEY}" "" "$INSTDIR\OpenVTS-Live.exe"
  WriteRegStr HKCU "${PRODUCT_DIR_REGKEY}" "Path" "$INSTDIR"

  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "DisplayName" "${PRODUCT_NAME} ${PRODUCT_VERSION}"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "DisplayVersion" "${PRODUCT_VERSION}"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "Publisher" "${PRODUCT_PUBLISHER}"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "DisplayIcon" "$INSTDIR\OpenVTS-Live.exe,0"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "URLInfoAbout" "${PRODUCT_WEB_SITE}"
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "UninstallString" '"$INSTDIR\uninst.exe"'
  WriteRegStr HKCU "${PRODUCT_UNINST_KEY}" "QuietUninstallString" '"$INSTDIR\uninst.exe" /S'
  WriteRegDWORD HKCU "${PRODUCT_UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${PRODUCT_UNINST_KEY}" "NoRepair" 1

  ; Record a read-only migration handoff when moving to another install directory
  ; or reinstalling after a data-preserving uninstall.  The old directory is never
  ; recursively cleaned here; the new install imports from it with user consent.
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
    MessageBox MB_ICONINFORMATION|MB_OK "OpenVTS-Live 已成功卸载。"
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
  IfFileExists "$INSTDIR\OpenVTS-Live.exe" un_inst_sanity_ok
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

  ; Remove shortcuts
  Delete "$DESKTOP\OpenVTS-Live.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\OpenVTS-Live.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\OpenVTS-Live 更新与环境管理.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\卸载 OpenVTS-Live.lnk"
  RMDir "$SMPROGRAMS\OpenVTS-Live"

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
  Delete "$INSTDIR\OpenVTS-Live.exe"
  Delete "$INSTDIR\uninst.exe"
  ${If} $R8 == 3
    MessageBox MB_ICONINFORMATION|MB_OK "已卸载程序入口；旧版缺少逐文件清单或检测到用户新增/修改文件，已保留 runtime/skills 中的非官方/修改文件：$\r$\n$INSTDIR" /SD IDOK
  ${ElseIf} $R8 != 0
    MessageBox MB_ICONEXCLAMATION|MB_OK "程序文件清理未完全成功（代码 $R8），已保留 runtime/skills 中的剩余文件：$\r$\n$INSTDIR" /SD IDOK
  ${EndIf}

  ; Remove HKCU registry entries
  DeleteRegKey HKCU "${PRODUCT_UNINST_KEY}"
  DeleteRegKey HKCU "${PRODUCT_DIR_REGKEY}"

  ; Only removes $INSTDIR when it is empty (preserved data/ is never harmed)
  RMDir "$INSTDIR"

  Call un.ScheduleSelfCleanupIfLocked

  SetAutoClose true
SectionEnd

