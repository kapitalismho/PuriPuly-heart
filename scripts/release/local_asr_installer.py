from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from scripts.release.native_installer_cleanup import normalize_windows_relative

SOURCES = ("huggingface", "hf_mirror")


def _string(value: str) -> str:
    return "'" + value.replace("'", "''").replace("\n", "' + #10 + '") + "'"


def _function(name: str, result: str, rows: list[tuple[int, str]], *, files: bool = False) -> str:
    arguments = "ModelIndex: Integer; FileIndex: Integer" if files else "ModelIndex: Integer"
    selector = "(ModelIndex * 100) + FileIndex" if files else "ModelIndex"
    return "\n".join(
        [
            f"function {name}({arguments}): {result};",
            "begin",
            f"  case {selector} of",
            *(f"    {key}: Result := {value};" for key, value in rows),
            "  else",
            "    RaiseException('Unknown canonical ASR model or file index.');",
            "  end;",
            "end;",
            "",
        ]
    )


def render_model_data(data: dict[str, Any]) -> str:
    version, models = data["settings_version"], data["models"]
    if type(version) is not int or version < 1 or not models:
        raise ValueError("Setup requires the settings version and the required CPU models")
    files = []
    receipts = []
    for index, model in enumerate(models):
        if normalize_windows_relative(model["folder"]) != model["folder"] or "/" in model["folder"]:
            raise ValueError("Setup model directory must be a safe single component")
        if not 0 < len(model["files"]) < 100:
            raise ValueError("Setup requires between one and 99 files per model")
        for number, file in enumerate(model["files"]):
            normalize_windows_relative(file["path"])
            if (
                type(file["bytes"]) is not int
                or file["bytes"] < 0
                or not re.fullmatch(r"[0-9a-f]{64}", file["sha256"])
                or any(not file["urls"][source].startswith("https://") for source in SOURCES)
            ):
                raise ValueError("Setup assets require HTTPS sources, sizes and SHA256 values")
            files.append((index * 100 + number, file))
        by_name = {source["name"]: source["receipt"] for source in model["sources"]}
        receipts.append([by_name[source] for source in SOURCES])
    numbered = list(enumerate(models))
    return "\n".join(
        [
            f"#define CanonicalSettingsVersion {version}",
            "",
            "function AsrModelCount(): Integer;",
            "begin",
            f"  Result := {len(models)};",
            "end;",
            "",
            _function("AsrModelId", "String", [(i, _string(m["id"])) for i, m in numbered]),
            _function(
                "AsrInstallDirname", "String", [(i, _string(m["folder"])) for i, m in numbered]
            ),
            _function("AsrFileCount", "Integer", [(i, str(len(m["files"]))) for i, m in numbered]),
            _function(
                "AsrModelSize",
                "Int64",
                [(i, str(sum(file["bytes"] for file in m["files"]))) for i, m in numbered],
            ),
            _function(
                "AsrFilePath",
                "String",
                [(key, _string(file["path"].replace("/", "\\"))) for key, file in files],
                files=True,
            ),
            _function(
                "AsrFileSize",
                "Int64",
                [(key, str(file["bytes"])) for key, file in files],
                files=True,
            ),
            _function(
                "AsrFileSha256",
                "String",
                [(key, _string(file["sha256"])) for key, file in files],
                files=True,
            ),
            _function(
                "AsrPrimaryUrl",
                "String",
                [(key, _string(file["urls"]["huggingface"])) for key, file in files],
                files=True,
            ),
            _function(
                "AsrMirrorUrl",
                "String",
                [(key, _string(file["urls"]["hf_mirror"])) for key, file in files],
                files=True,
            ),
            "function AsrInstalledManifest(ModelIndex: Integer; SourceName: String): String;",
            "begin",
            "  if (SourceName <> 'huggingface') and (SourceName <> 'hf_mirror') then",
            "    RaiseException('Unsupported canonical ASR source.');",
            "  case ModelIndex of",
            *(
                f"    {index}: if SourceName = 'hf_mirror' then Result := {_string(mirror)}\n"
                f"       else Result := {_string(primary)};"
                for index, (primary, mirror) in enumerate(receipts)
            ),
            "  else",
            "    RaiseException('Unknown canonical ASR model index.');",
            "  end;",
            "end;",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--installer-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    data = json.loads(args.installer_data.read_text(encoding="utf-8"))
    args.output.write_text(render_model_data(data), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
