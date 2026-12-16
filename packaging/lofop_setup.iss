; Inno Setup 6 script for the LOFOP Models Generator (LOFOP Studio) on Windows.
;
; Build the app folder first (packaging\build_windows.ps1 does every step):
;     pyinstaller --noconfirm --clean packaging\lofop_models_generator.spec
; then compile this script, passing the version from src\lmg\__init__.py:
;     iscc /DAppVersion=0.3.0 packaging\lofop_setup.iss
;
; Output: dist\installer\LOFOP-Models-Generator-v<version>-win64-setup.exe.
;
; A single setup .exe holds at most about 2 GB, and a GitHub release asset at most
; 2 GiB. If the compressed app is larger (PyTorch with CUDA can be), compile with
; /DSplitPayload: the payload then goes to -1.bin, -2.bin ... files of under 2 GB
; that must be shipped next to the .exe. build_windows.ps1 does this automatically.

#ifndef AppVersion
  #error AppVersion is not defined: compile with iscc /DAppVersion=X.Y.Z (build_windows.ps1 reads it from src\lmg\__init__.py)
#endif
#define AppName "LOFOP Models Generator"
#define AppExe "LOFOP-Models-Generator.exe"
#define AppPublisher "LOFOP Project"
#define AppURL "https://github.com/tedo001/lofop-models-generator"

[Setup]
; Keep this AppId for every release: it is how upgrades and uninstall find the app.
AppId={{4CF9D3A0-4E04-4CC8-A881-43761391CB8C}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} v{#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}/issues
AppUpdatesURL={#AppURL}/releases
AppCopyright=Apache License 2.0
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
VersionInfoProductVersion={#AppVersion}
VersionInfoDescription={#AppName} v{#AppVersion} Setup
VersionInfoCompany={#AppPublisher}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=..\dist\installer
OutputBaseFilename=LOFOP-Models-Generator-v{#AppVersion}-win64-setup
SetupIconFile=lofop-studio.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName} v{#AppVersion}
WizardStyle=modern
; Per-user (no administrator rights) or all-users install, chosen in a dialog.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
#ifdef SplitPayload
DiskSpanning=yes
; 1.9 GB slices stay under both the setup and the GitHub asset size limits.
DiskSliceSize=1900000000
#endif
; Close a running copy before files are replaced.
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Remove the previous build's program files before an upgrade, so DLLs from an
; older PyTorch never mix with the new ones. User data lives elsewhere.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\LOFOP-Models-Generator\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\NOTICE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; Comment: "Train, validate and export LOFOP models"
Name: "{autoprograms}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Only the program folder (and caches written there). Runs, datasets and models
; in %USERPROFILE%\LOFOP-Studio are the user's work and are kept.
Type: filesandordirs; Name: "{app}"

[Code]
function HasNvidiaDriver(): Boolean;
begin
  Result := FileExists(ExpandConstant('{sys}\nvidia-smi.exe'))
    or FileExists(ExpandConstant('{commonpf64}\NVIDIA Corporation\NVSMI\nvidia-smi.exe'));
end;

function InitializeSetup(): Boolean;
begin
  Result := True;
  if (not WizardSilent()) and (not HasNvidiaDriver()) then
    Result := MsgBox('No NVIDIA driver was found on this PC.' + #13#10 + #13#10 +
      'LOFOP Models Generator trains models only on an NVIDIA GPU with CUDA. Without ' +
      'one you can still prepare datasets, validate, predict and export, but Start ' +
      'Training stays disabled.' + #13#10 + #13#10 + 'Install anyway?',
      mbConfirmation, MB_YESNO) = IDYES;
end;
