function NativeManifestPath(): String;
begin
  Result := ExpandConstant('{app}\native-artifact-manifest.json');
end;

function RunNativeLegacyCleanup(): Boolean;
var
  Temporary: String;
  Parameters: String;
  ResultCode: Integer;
  ResultText: AnsiString;
begin
  Result := False;
  Temporary := ExpandConstant('{tmp}\');
  try
    ExtractTemporaryFile('native-cleanup.ps1');
    ExtractTemporaryFile(ExtractFileName('{#NativeCleanupPlan}'));
    ExtractTemporaryFile('native-artifact-manifest.json');
    Parameters := '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' +
      Temporary + 'native-cleanup.ps1" -Root "' + ExpandConstant('{app}') +
      '" -Plan "' + Temporary + ExtractFileName('{#NativeCleanupPlan}') +
      '" -CurrentManifest "' + Temporary + 'native-artifact-manifest.json' +
      '" -ResultFile "' + Temporary + 'native-cleanup-result.txt"';
    if FileExists(NativeManifestPath()) then
      Parameters := Parameters + ' -PreviousManifest "' + NativeManifestPath() + '"'
    else
      Log('Native legacy cleanup: no previous version file list.');
    if not Exec(
      ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
      Parameters, '', SW_HIDE, ewWaitUntilTerminated, ResultCode
    ) then begin
      Log('Native legacy cleanup could not start.');
      exit;
    end;
    if LoadStringFromFile(Temporary + 'native-cleanup-result.txt', ResultText) then
      Log('Native legacy cleanup: ' + UTF8Decode(ResultText));
    Result := ResultCode = 0;
  except
    Log('Native legacy cleanup skipped: ' + GetExceptionMessage());
  end;
end;

procedure CompleteNativeLegacyCleanup();
begin
  if RunNativeLegacyCleanup() and not CopyFile(
    ExpandConstant('{tmp}\native-artifact-manifest.json'), NativeManifestPath(), False
  ) then
    Log('Native legacy cleanup: this version file list was not stored.');
end;
