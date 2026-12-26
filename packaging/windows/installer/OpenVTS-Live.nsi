; OpenVTS-Live Windows Installer (NSIS v3.13, Unicode)
; Modeled after BugCode_taskkill.nsi. Compiled by scripts/build_windows_release.py, which passes:
;   /DVERSION=<x.y.z> /DVERSION_4=<x.y.z.0> /DSOURCE_DIR=<output>/OpenVTS-Live
;   /DOUTPUT_DIR=<output> /DICON_FILE=<ico> /DLICENSE_FILE=<LICENSE> /DCHANGELOG_FILE=<CHANGELOG.txt>

Unicode True
ManifestDPIAware true
RequestExecutionLevel user

!ifndef VERSION
  !define VERSION "0.7.0"
!endif
!ifndef VERSION_4
  !define VERSION_4 "0.7.0.0"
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
!define MUI_UNCONFIRMPAGE_TEXT_TOP "确定要卸载 OpenVTS-Live 吗？"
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
Var ChangelogDialog
Var ChangelogEdit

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
      ; Force existing location (overrides /D= mismatch to prevent duplicate installs)
      StrCpy $INSTDIR "$0"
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
    ; Lock install path & Browse button to prevent duplicate installs
    EnableWindow $mui.DirectoryPage.Directory 0
    EnableWindow $mui.DirectoryPage.BrowseButton 0

    ${If} $PrevVersion == "${PRODUCT_VERSION}"
      SendMessage $mui.DirectoryPage.Text ${WM_SETTEXT} 0 "STR:检测到已安装 OpenVTS-Live（$PrevVersion），本次将覆盖更新至 ${PRODUCT_VERSION}。$\r$\n为避免重复安装，安装位置已锁定；你的个人数据、人设、声线与记忆库将完整保留。"
    ${Else}
      SendMessage $mui.DirectoryPage.Text ${WM_SETTEXT} 0 "STR:检测到已安装 OpenVTS-Live（$PrevVersion），本次将原地升级至 ${PRODUCT_VERSION}。$\r$\n为避免重复安装，安装位置已锁定；你的个人数据、人设、声线与记忆库将完整保留。"
    ${EndIf}

    ; Change action button from 安装(&I) to 升级(&U)
    GetDlgItem $0 $HWNDPARENT 1
    SendMessage $0 ${WM_SETTEXT} 0 "STR:升级(&U)"
  ${EndIf}
FunctionEnd

Function DirectoryPageLeave
  ${If} $IsUpgrade == 1
    StrCpy $INSTDIR "$ExistingInstDir"
  ${EndIf}
FunctionEnd

Function .onVerifyInstDir
  ; Reject drive roots / too-short paths (e.g. C:\ or C:\).
  StrLen $0 $INSTDIR
  ${If} $0 <= 3
    Abort
  ${EndIf}
FunctionEnd

Section "MainSection" SEC01
  SetShellVarContext current
  ${If} $IsUpgrade == 1
    StrCpy $INSTDIR "$ExistingInstDir"
  ${EndIf}
  StrLen $0 $INSTDIR
  ${If} $0 <= 3
    Abort
  ${EndIf}
  !insertmacro StopRunningOpenVTS install

  ; Remove legacy shortcuts
  Delete "$DESKTOP\OpenVTS-Live.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\OpenVTS-Live.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\OpenVTS-Live 更新与环境管理.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\卸载 OpenVTS-Live.lnk"
  RMDir "$SMPROGRAMS\OpenVTS-Live"

  ; Upgrade-safe: refresh program files, NEVER delete or overwrite $INSTDIR\data
  Delete "$INSTDIR\OpenVTS-Live.exe"
!ifdef LITE_BUILD
  ; Lite upgrades keep a previously prepared runtime\python (avoid re-downloading)
  RMDir /r "$INSTDIR\runtime\app"
  RMDir /r "$INSTDIR\runtime\assets"
!else
  RMDir /r "$INSTDIR\runtime"
!endif
  RMDir /r "$INSTDIR\skills"

  ; Install the strict 4-item layout: OpenVTS-Live.exe, data/, skills/, runtime/
  SetOutPath "$INSTDIR"
  SetOverwrite ifdiff
  File "${SOURCE_DIR}\OpenVTS-Live.exe"

  SetOutPath "$INSTDIR\runtime"
  File /r "${SOURCE_DIR}\runtime\*"

  SetOutPath "$INSTDIR\skills"
  File /r "${SOURCE_DIR}\skills\*"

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

Function un.ParseDeleteUserData
  ; Sets $DeleteUserData to 1 only when an exact /DELETEUSERDATA token is present.
  Push $R4
  Push $R5
  Push $R6
  Push $R7
  Push $R8
  Push $R9
  ${GetParameters} $R9
  StrCpy $DeleteUserData 0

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
    IntOp $R5 $R5 + 1
    StrCpy $R9 $R9 "" $R5
    Goto un_du_loop
  un_du_found:
    StrCpy $DeleteUserData 1
  un_du_done:
  Pop $R9
  Pop $R8
  Pop $R7
  Pop $R6
  Pop $R5
  Pop $R4
FunctionEnd

Function un.onInit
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

  ; Decide whether to delete personal data BEFORE removing program files.
  ; Default is to KEEP data (interactive MB_DEFBUTTON2 = No; silent = keep unless /DELETEUSERDATA).
  ${If} $DeleteUserData == 1
    RMDir /r "$INSTDIR\data"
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
    MessageBox MB_ICONQUESTION|MB_YESNO|MB_DEFBUTTON2 "是否同时删除个人数据（人设、声线、记忆库与语音模型）？$\r$\n$\r$\n选择「否」将保留以下文件夹，方便日后重新安装时继续使用：$\r$\n$INSTDIR\data" IDNO un_data_prompt_done
    RMDir /r "$INSTDIR\data"
  un_data_prompt_done:
  ${EndIf}

  ; Remove shortcuts
  Delete "$DESKTOP\OpenVTS-Live.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\OpenVTS-Live.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\OpenVTS-Live 更新与环境管理.lnk"
  Delete "$SMPROGRAMS\OpenVTS-Live\卸载 OpenVTS-Live.lnk"
  RMDir "$SMPROGRAMS\OpenVTS-Live"

  ; Remove program files (data/ is handled above)
  Delete "$INSTDIR\OpenVTS-Live.exe"
  RMDir /r "$INSTDIR\runtime"
  RMDir /r "$INSTDIR\skills"
  Delete "$INSTDIR\uninst.exe"

  ; Remove HKCU registry entries
  DeleteRegKey HKCU "${PRODUCT_UNINST_KEY}"
  DeleteRegKey HKCU "${PRODUCT_DIR_REGKEY}"

  ; Only removes $INSTDIR when it is empty (preserved data/ is never harmed)
  RMDir "$INSTDIR"

  Call un.ScheduleSelfCleanupIfLocked

  SetAutoClose true
SectionEnd

