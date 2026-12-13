; Inno Setup script for the LOFOP Models Generator (LOFOP Studio) on Windows.
;
; Build the app folder first (packaging\build_windows.ps1 does both steps):
;     pyinstaller --noconfirm --clean packaging\lofop-studio.spec
; then compile this script with Inno Setup 6:
;     iscc /DAppVersion=0.2.0 packaging\installer.iss
;
; The output goes to dist\installer\: LOFOP-Studio-<version>-Setup.exe plus
; LOFOP-Studio-<version>-Setup-1.bin (and -2.bin ...). PyTorch with CUDA is
; larger than the 2 GB a single setup .exe can hold, so the payload is split
; into .bin files: ship the .exe and every .bin together, in one folder.

#ifndef AppVersion
  #define AppVersion "0.2.0"
#endif
#define AppName "LOFOP Models Generator"
#define AppShortName "LOFOP Studio"
#define AppExe "LOFOP-Studio.exe"
#define AppPublisher "DURGAMANI SASIKUMAR"
#define AppURL "https://github.com/tedo001/lofop-models-generator"

[Setup]
; Keep this AppId for every release: it is how upgrades and uninstall find the app.
AppId={{4CF9D3A0-4E04-4CC8-A881-43761391CB8C}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}/issues
AppUpdatesURL={#AppURL}/releases
DefaultDirName={autopf}\{#AppShortName}
DefaultGroupName={#AppShortName}
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=..\dist\installer
OutputBaseFilename=LOFOP-Studio-{#AppVersion}-Setup
SetupIconFile=lofop-studio.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
WizardStyle=modern
; Per-user or all-users install; per-user needs no administrator rights.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
; Several GB of CUDA libraries: strong solid compression, split into 2 GB slices.
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
DiskSpanning=yes
DiskSliceSize=max
; Close a running copy before files are replaced.
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\LOFOP-Studio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\NOTICE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppShortName}"; Filename: "{app}\{#AppExe}"; Comment: "Train, validate and export LOFOP models"
Name: "{autodesktop}\{#AppShortName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppShortName}}"; Flags: nowait postinstall skipifsilent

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
      'LOFOP Studio trains models only on an NVIDIA GPU with CUDA. Without one you ' +
      'can still prepare datasets, validate, predict and export, but Start Training ' +
      'stays disabled.' + #13#10 + #13#10 + 'Install anyway?',
      mbConfirmation, MB_YESNO) = IDYES;
end;
