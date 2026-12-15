#define PhotoFontRelativeDir PackagedApplicationRoot + "puripuly_heart\data\fonts\photo"

[Files]
Source: "{tmp}\photo-fonts\*"; DestDir: "{app}\{#PhotoFontRelativeDir}"; Flags: external ignoreversion skipifsourcedoesntexist

[Code]
type
  TPhotoFont = record
    Name, Source, Digest: String;
    Size: Int64;
  end;

var
  PhotoFonts: array of TPhotoFont;
  PhotoFontCatalog: TArrayOfString;

function PhotoFontRoot(): String;
begin
  Result := ExpandConstant('{app}\{#PhotoFontRelativeDir}');
end;

function PhotoFontLanguage(): String;
begin
  Result := 'general';
  if ActiveLanguage = 'korean' then Result := 'ko'
  else if ActiveLanguage = 'japanese' then Result := 'ja'
  else if ActiveLanguage = 'chinesesimplified' then Result := 'zh-CN'
  else if ActiveLanguage = 'chinesetraditional' then Result := 'zh-TW';
end;

function PlanPhotoFonts(): Int64;
var
  I, N: Integer;
  Fields: TArrayOfString;
  Font: TPhotoFont;
  Path: String;
begin
  Result := 0;
  SetArrayLength(PhotoFonts, 0);
#ifdef SkipPhotoModelProvisioning
  exit;
#endif
  try
    if GetArrayLength(PhotoFontCatalog) = 0 then begin
      ExtractTemporaryFile('photo-fonts.txt');
      if not LoadStringsFromFile(ExpandConstant('{tmp}\photo-fonts.txt'), PhotoFontCatalog) then exit;
    end;
    for I := 0 to GetArrayLength(PhotoFontCatalog) - 1 do begin
      Fields := StringSplit(PhotoFontCatalog[I], ['|'], stAll);
      if (Fields[0] <> PhotoFontLanguage()) or (Fields[1] <> 'bold') then continue;
      Font.Size := StrToInt64(Fields[3]);
      Font.Digest := Fields[4];
      Font.Source := 'https://raw.githubusercontent.com/' + Fields[5];
      Path := Fields[5];
      StringChangeEx(Path, '/', '\', True);
      Font.Name := ExtractFileName(Path);
      Path := AddBackslash(PhotoFontRoot()) + Font.Name;
      if not AsrPathIsPlain(Path) then continue;
      if FileExists(Path) and not AsrFileIsPlain(Path) then continue;
      if not WizardIsTaskSelected('redownloadasr') and
         ValidateLocalSttAsset(PhotoFontRoot(), Font.Name, Font.Size) and
         (CompareText(GetSHA256OfFile(Path), Font.Digest) = 0) then continue;
      N := GetArrayLength(PhotoFonts);
      SetArrayLength(PhotoFonts, N + 1);
      PhotoFonts[N] := Font;
      Result := Result + Font.Size;
    end;
  except
    Log('Photo fonts: optional catalog unavailable; using bundled fonts. ' + GetExceptionMessage);
    Result := 0;
  end;
end;

function FetchPhotoFont(Font: TPhotoFont; UseMirror: Boolean): Boolean;
var
  Url, TempName, Path: String;
begin
  Result := False;
  Url := Font.Source;
  if UseMirror then Url := 'https://gh-proxy.com/' + Url;
  TempName := Font.Name + '.download';
  Path := ExpandConstant('{tmp}\') + TempName;
  if FileExists(Path) and not DeleteFile(Path) then exit;
  if not DownloadLocalSttFile(Url, TempName, Font.Digest, Font.Size, Font.Name) then exit;
  Result := ValidateLocalSttAsset(ExpandConstant('{tmp}'), TempName, Font.Size) and
    (CompareText(GetSHA256OfFile(Path), Font.Digest) = 0);
end;

procedure RunSetupPhotoFonts();
var
  I: Integer;
  Root, Staging, Temp: String;
  Bytes, Free, Total, Needed: Int64;
  Mirror, Downloaded: Boolean;
  Font: TPhotoFont;
begin
  try
    Bytes := PlanPhotoFonts();
    if Bytes = 0 then exit;
    Root := PhotoFontRoot();
    Temp := ExpandConstant('{tmp}');
    Needed := Bytes + LocalSttDiskSpaceMargin;
    if CompareText(LocalSttStorageVolume(Temp), LocalSttStorageVolume(Root)) = 0 then
      Needed := Needed + Bytes;
    Staging := AddBackslash(Temp) + 'photo-fonts';
    if not AsrPathIsPlain(Root) or not ForceDirectories(Staging) or
       not GetSpaceOnDisk64(LocalSttStorageVolume(Temp), Free, Total) or (Free < Needed) or
       not GetSpaceOnDisk64(LocalSttStorageVolume(Root), Free, Total) or (Free < Needed) then begin
      Log('Photo fonts: storage unavailable; using bundled fonts.');
      exit;
    end;
    Mirror := PreferredLocalSttSource('mirror') = 'mirror';
    LocalSttRequiredDownloadBytes := Bytes;
    LocalSttCompletedDownloadBytes := 0;
    LocalSttDisplayedDownloadBytes := 0;
    DownloadPage.SetProgress(0, 10000);
    DownloadPage.Show;
    try
      for I := 0 to GetArrayLength(PhotoFonts) - 1 do begin
        Font := PhotoFonts[I];
        Downloaded := FetchPhotoFont(Font, Mirror);
        if not Downloaded and not DownloadPage.AbortedByUser then
          Downloaded := FetchPhotoFont(Font, not Mirror);
        if DownloadPage.AbortedByUser then break;
        if not Downloaded or not RenameFile(AddBackslash(Temp) + Font.Name + '.download',
           AddBackslash(Staging) + Font.Name) then
          Log('Photo fonts: bundled fallback for ' + Font.Name)
        else Log('Photo fonts: verified ' + Font.Name);
      end;
    finally
      DownloadPage.Hide;
      LocalSttPlanPrepared := False;
    end;
  except
    Log('Photo fonts: optional download failed; using bundled fonts. ' + GetExceptionMessage);
  end;
end;
