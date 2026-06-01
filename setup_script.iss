[Setup]
AppName=Medical Image AI
AppVersion=1.0
DefaultDirName={pf}\Medical Image AI
DefaultGroupName=Medical Image AI
OutputDir=userdocs:InnoSetupFiles
OutputBaseFilename=Medical_AI_Setup
Compression=lzma
SolidCompression=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "dist\app_main\app_main.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "dist\app_main\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Medical Image AI"; Filename: "{app}\app_main.exe"
Name: "{commondesktop}\Medical Image AI"; Filename: "{app}\app_main.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\app_main.exe"; Description: "{cm:LaunchProgram,Medical Image AI}"; Flags: nowait postinstall skipifsilent
