#define AppVersion "1.0.0"

[Setup]
AppId={{7BC3B08D-5B12-4D56-A353-031B15C819A4}}
AppName=ULTRON-Orchestrator
AppVersion={#AppVersion}
AppPublisher=Anderson Silvanto
DefaultDirName={autopf}\ULTRON-Orchestrator
DefaultGroupName=ULTRON-Orchestrator
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
Uninstallable=yes
UninstallDisplayName=ULTRON-Orchestrator
UninstallDisplayIcon={app}\ULTRON-Orchestrator.exe
OutputDir=..\dist
OutputBaseFilename=Setup-ULTRON-Orchestrator
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Criar ícone na Área de Trabalho"; GroupDescription: "Atalhos adicionais:"; Flags: checkedonce

[Files]
Source: "..\dist\ULTRON-Orchestrator.exe"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\ULTRON-Orchestrator"; Filename: "{app}\ULTRON-Orchestrator.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\ULTRON-Orchestrator"; Filename: "{app}\ULTRON-Orchestrator.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\ULTRON-Orchestrator.exe"; Description: "Iniciar ULTRON-Orchestrator"; Flags: postinstall nowait skipifsilent runasoriginaluser

; User data under {localappdata}\ULTRON-Orchestrator is intentionally preserved on uninstall.
