; SPDX-License-Identifier: GPL-3.0-or-later
; GeoRelief Desktop (KV-SLAM) One-Click Windows x64 Installer (NSIS 3 + MUI2)
; Supports in-place overwrite upgrade (auto-closes running app & local KV-SLAM sidecar),
; preserves user settings & local model cache, 100% Open-Source zlib/BSD (GPL-3.0 compatible).

Unicode True
!include "MUI2.nsh"
!include "x64.nsh"
!include "LogicLib.nsh"
!include "FileFunc.nsh"

!ifndef STAGE_DIR
  !define STAGE_DIR "stage"
!endif
!ifndef OUT_FILE
  !define OUT_FILE "dist\GeoRelief-Desktop-Setup-x64.exe"
!endif

!define APP_NAME "GeoRelief Desktop"
!define APP_VERSION "1.7.3"
!define APP_PUBLISHER "GeoRelief Open-Source Community (GPL-3.0)"
!define APP_URL "https://github.com/chengxixian/GeoRelief"
!define APP_EXE "georelief_desktop.exe"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\GeoReliefDesktop"

Name "${APP_NAME} ${APP_VERSION}"
OutFile "${OUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\GeoReliefDesktop"
InstallDirRegKey HKCU "${UNINST_KEY}" "InstallLocation"
RequestExecutionLevel user
SetCompressor lzma
SetOverwrite on

; Brand Icon
!define MUI_ICON "..\app\windows\runner\resources\app_icon.ico"
!define MUI_UNICON "..\app\windows\runner\resources\app_icon.ico"
!define MUI_ABORTWARNING
!define MUI_DIRECTORYPAGE_TEXT_TOP "请选择 ${APP_NAME} 的安装文件夹。若目标文件夹已存在旧版本，安装程序将自动关闭运行中的旧实例并直接覆盖升级，同时保留您的主题偏好、计算设备设置与本地模型缓存。"
!define MUI_FINISHPAGE_RUN "$INSTDIR\${APP_EXE}"
!define MUI_FINISHPAGE_RUN_TEXT "立即启动 ${APP_NAME}（首次打开自动引导配置 KV-SLAM 环境）"

; Wizard Pages
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "..\..\LICENSE"
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE OnDirectoryLeave
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "SimpChinese"

; If user browses directly to an existing GeoRelief folder whose name differs from
; "GeoReliefDesktop", NSIS appends "\GeoReliefDesktop". Detect the existing app in
; the parent folder and snap back so it performs a clean in-place overwrite upgrade.
Function OnDirectoryLeave
  ${IfNot} ${FileExists} "$INSTDIR\${APP_EXE}"
    ${GetParent} "$INSTDIR" $R0
    ${If} $R0 != ""
      ${If} ${FileExists} "$R0\${APP_EXE}"
        StrCpy $INSTDIR "$R0"
      ${EndIf}
    ${EndIf}
  ${EndIf}
FunctionEnd

!macro StopRunningGeoRelief
  DetailPrint "正在检查并关闭运行中的 ${APP_NAME} 与本地 KV-SLAM 引擎..."
  nsExec::ExecToStack `taskkill /F /T /IM "${APP_EXE}"`
  Pop $0
  Pop $1
  ; Stop only the local GeoRelief KV-SLAM sidecar (port 18765) without affecting other Python apps
  nsExec::ExecToStack `powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -Command "Get-CimInstance Win32_Process | Where-Object { $$_.Name -eq 'python.exe' -and ($$_.CommandLine -like '*server.app*18765*' -or $$_.CommandLine -like '*server\app.py*18765*') } | ForEach-Object { Stop-Process -Id $$_.ProcessId -Force -ErrorAction SilentlyContinue }"`
  Pop $0
  Pop $1
  Sleep 500
!macroend

Section "GeoRelief Desktop 主程序与 KV-SLAM 引擎" SecMain
  SectionIn RO
  SetOverwrite on

  ; Close any running GeoRelief Desktop / KV-SLAM sidecar so overwrite-install never hits file locks
  !insertmacro StopRunningGeoRelief

  ; Ensure target directory exists and handle in-place overwrite cleanly
  CreateDirectory "$INSTDIR"
  ${If} ${FileExists} "$INSTDIR\${APP_EXE}"
    DetailPrint "检测到已有安装目录，正在准备覆盖升级..."
    ; Wait up to 5 seconds for OS file handles to fully release
    StrCpy $R1 0
    ${DoWhile} $R1 < 10
      SetFileAttributes "$INSTDIR\${APP_EXE}" NORMAL
      Delete "$INSTDIR\${APP_EXE}"
      ${IfNot} ${FileExists} "$INSTDIR\${APP_EXE}"
        ${ExitDo}
      ${EndIf}
      Sleep 500
      IntOp $R1 $R1 + 1
    ${Loop}

    ; Also clear locked/stale app-owned files & internal directories before extracting fresh payload
    ; (Never touches unrelated user files or external D:\tool caches / runtime\venv)
    SetFileAttributes "$INSTDIR\flutter_windows.dll" NORMAL
    Delete "$INSTDIR\flutter_windows.dll"
    SetFileAttributes "$INSTDIR\LICENSE.txt" NORMAL
    Delete "$INSTDIR\LICENSE.txt"
    SetFileAttributes "$INSTDIR\native_assets.json" NORMAL
    Delete "$INSTDIR\native_assets.json"
    SetFileAttributes "$INSTDIR\Uninstall.exe" NORMAL
    Delete "$INSTDIR\Uninstall.exe"
    RMDir /r "$INSTDIR\data"
    RMDir /r "$INSTDIR\engine"
    RMDir /r "$INSTDIR\runtime\python-embed"
  ${EndIf}

  SetOutPath "$INSTDIR"

  ; Copy all staged files (Flutter Windows Release + KV-SLAM Engine + Embeddable Python)
  File /r "${STAGE_DIR}\*.*"

  ; Create Start Menu & Desktop Shortcuts
  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\卸载 ${APP_NAME}.lnk" "$INSTDIR\Uninstall.exe" "" "$INSTDIR\Uninstall.exe" 0
  CreateShortcut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0

  ; Associate .kvmap project archives (per-user HKCU, zero admin elevation needed)
  WriteRegStr HKCU "Software\Classes\.kvmap" "" "GeoRelief.KVMap"
  WriteRegStr HKCU "Software\Classes\GeoRelief.KVMap" "" "GeoRelief KV-SLAM Map Archive"
  WriteRegStr HKCU "Software\Classes\GeoRelief.KVMap\DefaultIcon" "" "$INSTDIR\${APP_EXE},0"
  WriteRegStr HKCU "Software\Classes\GeoRelief.KVMap\shell\open\command" "" '"$INSTDIR\${APP_EXE}" "%1"'

  ; Write Uninstaller & Add/Remove Programs metadata
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "${APP_NAME} ${APP_VERSION} (KV-SLAM)"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "${APP_PUBLISHER}"
  WriteRegStr HKCU "${UNINST_KEY}" "URLInfoAbout" "${APP_URL}"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\${APP_EXE}"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  !insertmacro StopRunningGeoRelief

  ; Remove shortcuts
  Delete "$DESKTOP\${APP_NAME}.lnk"
  RMDir /r "$SMPROGRAMS\${APP_NAME}"

  ; Remove registry entries
  DeleteRegKey HKCU "${UNINST_KEY}"
  DeleteRegKey HKCU "Software\Classes\.kvmap"
  DeleteRegKey HKCU "Software\Classes\GeoRelief.KVMap"
  DeleteRegValue HKCU "Software\Microsoft\DirectX\UserGpuPreferences" "$INSTDIR\${APP_EXE}"

  ; Safely remove only GeoRelief-owned files/folders (preserves any unrelated user files in the folder)
  Delete "$INSTDIR\${APP_EXE}"
  Delete "$INSTDIR\flutter_windows.dll"
  Delete "$INSTDIR\LICENSE.txt"
  Delete "$INSTDIR\native_assets.json"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir /r "$INSTDIR\data"
  RMDir /r "$INSTDIR\engine"
  RMDir /r "$INSTDIR\runtime"
  RMDir "$INSTDIR"
SectionEnd
