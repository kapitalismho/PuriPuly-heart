"""Write what the Python app installs, and what it accepts as installed, to protocol/values/models.

python scripts/protocol/export_models.py            write every file
python scripts/protocol/export_models.py --check    compare with the files already there

catalog.json    every speech and translation model with its files and addresses, the order of the
                sources for each locale, both graphics runtimes and the retired models
receipts.json   installed-manifest.json as Python writes it, and small model folders with the
                state Python finds them in
runtimes.json   the checksum of a small folder, and archives with the files Python takes from them
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/models"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

LOCALES = (
    None,
    "",
    "en",
    "ko",
    "ja",
    "ru",
    "zh-CN",
    "zh_CN",
    " ZH-cn ",
    "zh-HK",
    "zh-Hant-HK",
    "zh-TW",
    "zh",
)
RECEIPT = "installed-manifest.json"


def specs() -> tuple[list[Any], list[Any]]:
    from puripuly_heart.core.local_asr import local_gpu_assets, local_stt_assets
    from puripuly_heart.core.local_translation import assets

    speech = [
        local_stt_assets.load_local_stt_asset_manifest(model_id)
        for model_id in local_stt_assets.REQUIRED_CPU_LOCAL_STT_MODEL_IDS
    ]
    speech += [
        local_gpu_assets.load_local_gpu_asset_manifest(model_id)
        for model_id in local_stt_assets.LOCAL_GPU_MODEL_IDS
    ]
    return speech, [assets.e4b_gemma_spec(), assets.gemma_26b_spec()]


def urls(sources: dict[str, Any], remote: dict[str, str]) -> dict[str, str]:
    from huggingface_hub import hf_hub_url

    from puripuly_heart.core.model_download_sources import HF_MIRROR_ENDPOINT

    found = {}
    for name, source in sources.items():
        if name == "huggingface":
            path = remote[name]
            found[name] = hf_hub_url(source.repo_id, path, revision=source.revision)
            found["hf_mirror"] = hf_hub_url(
                source.repo_id, path, revision=source.revision, endpoint=HF_MIRROR_ENDPOINT
            )
        else:
            found[name] = source.download_url_template.format(path=remote[name])
    return found


def catalog() -> dict[str, Any]:
    from puripuly_heart.core.local_asr import cuda_package as speech_cuda
    from puripuly_heart.core.local_asr import retired_cpu_assets as retired
    from puripuly_heart.core.local_translation import cuda_package as llama_cuda
    from puripuly_heart.core.local_translation.assets import RETIRED_MANAGED_GEMMA_INSTALLS
    from puripuly_heart.core.local_translation.runtime_profile import LLAMA_CPP_RUNTIME_DIRNAME
    from puripuly_heart.core.model_download_sources import (
        MODEL_DOWNLOAD_SOURCES,
        model_download_source_candidates,
    )

    speech, translation = specs()
    models = []
    for model in (*speech, *translation):
        is_speech = model in speech
        files = [
            {
                "path": file.relative_path if is_speech else file.filename,
                "bytes": file.size_bytes,
                "sha256": file.sha256,
                "urls": urls(
                    model.sources,
                    {
                        name: file.remote_path_for_source(name) if is_speech else file.filename
                        for name in model.sources
                    },
                ),
            }
            for file in (model.files if is_speech else model.assets)
        ]
        registered = tuple(model.sources)
        models.append(
            {
                "id": model.model_id,
                "folder": model.install_dirname,
                "files": files,
                "sources": [
                    [locale, list(model_download_source_candidates(registered, locale=locale))]
                    for locale in LOCALES
                ],
                "chosen": {
                    source: list(
                        model_download_source_candidates(registered, locale="en", explicit=source)
                    )
                    for source in MODEL_DOWNLOAD_SOURCES
                },
            }
        )
    return {
        "models": models,
        "runtimes": [
            {
                "folder": folder,
                "version": package.version,
                "tree_sha256": package.tree_sha256,
                "downloads": [[item.url, item.size, item.sha256] for item in package.downloads],
            }
            for folder, package in (
                (speech_cuda_folder(), speech_cuda.PACKAGE),
                (LLAMA_CPP_RUNTIME_DIRNAME, llama_cuda.PACKAGE),
            )
        ],
        "retired": [
            {
                "id": model_id,
                "engine": retired._RETIRED_ENGINES[model_id],
                "files": [[path, *facts] for path, facts in payload.items()],
            }
            for model_id, payload in retired._RETIRED_PAYLOADS.items()
        ]
        + [
            {"id": model_id, "engine": "", "files": [[filename, 0, ""]]}
            for model_id, filename in RETIRED_MANAGED_GEMMA_INSTALLS
        ],
    }


def speech_cuda_folder() -> str:
    import asyncio
    from unittest.mock import patch

    from puripuly_heart.core.local_asr import cuda_package

    folders = []

    async def remember(package: Any, *, runtime_dirname: str, **_: Any) -> Path:
        folders.append(runtime_dirname)
        return Path()

    with patch.object(cuda_package, "ensure_gpu_package", remember):
        asyncio.run(cuda_package.ensure_asr_cuda(allow_download=False))
    return folders[0]


def written(model: Any, source: str) -> str:
    from puripuly_heart.core.local_asr.local_stt_assets import InstalledLocalSTTManifest
    from puripuly_heart.core.local_translation.assets import InstalledGemmaManifest

    if hasattr(model, "engine"):
        receipt = InstalledLocalSTTManifest(
            manifest_version=model.installed_manifest_version,
            model_id=model.model_id,
            engine=model.engine,
            install_dirname=model.install_dirname,
            selected_source=source,
            selected_revision=model.sources["huggingface"].revision,
        )
    else:
        receipt = InstalledGemmaManifest.expected(model)
    return json.dumps(receipt.to_dict(), ensure_ascii=False, indent=2)


def state(model: Any, folder: Path) -> str:
    from puripuly_heart.core.local_asr.local_stt_assets import inspect_local_stt_install_state
    from puripuly_heart.core.local_translation.assets import inspect_gemma_install

    if hasattr(model, "engine"):
        return inspect_local_stt_install_state(model_dir=folder, manifest=model).status
    return inspect_gemma_install(folder, spec=model).status


def folders() -> list[dict[str, Any]]:
    speech, translation = specs()
    content = {"main.bin": "main file", "more/second.txt": "second"}
    speech_model = replace(
        speech[0],
        files=tuple(
            replace(
                speech[0].files[0],
                relative_path=path,
                size_bytes=len(text),
                sha256=hashlib.sha256(text.encode()).hexdigest(),
            )
            for path, text in content.items()
        ),
    )
    translation_model = replace(
        translation[0],
        assets=tuple(
            replace(
                translation[0].assets[0],
                filename=path,
                size_bytes=len(text),
                sha256=hashlib.sha256(text.encode()).hexdigest(),
            )
            for path, text in content.items()
        ),
    )
    cases = []
    for model in (speech_model, translation_model):
        receipt = json.loads(written(model, "huggingface"))

        def changed(receipt: dict[str, Any] = receipt, **fields: Any) -> str:
            return json.dumps({**receipt, **fields})

        receipts = {
            "as written": json.dumps(receipt, indent=2),
            "after a byte order mark": "\ufeff" + json.dumps(receipt),
            "another version": changed(manifest_version=2),
            "another model": changed(model_id="another"),
            "not JSON": '{"manifest_version": 1',
            "not an object": "[1]",
            "empty": "",
            "none": None,
            **{f"without {name}": without(receipt, name) for name in receipt},
        }
        if "engine" in receipt:
            receipts |= {
                "another engine": changed(engine="another"),
                "another folder": changed(install_dirname="another"),
                "from the mirror": changed(selected_source="hf_mirror"),
                "from an unknown source": changed(selected_source="modelscope"),
                "an old revision": changed(selected_revision="0" * 40),
            }
        else:
            receipts |= {
                "another repository": changed(repo_id="another/repo"),
                "an old revision": changed(revision="0" * 40),
                "another licence": changed(license="MIT", license_url="", upstream_repo_id=""),
                "files in another order": changed(files=receipt["files"][::-1]),
                "a file less": changed(files=receipt["files"][:1]),
            }
        whole = dict(content)
        variants = [(name, text, whole) for name, text in receipts.items()]
        good = receipts["as written"]
        variants += [
            ("a file is missing", good, {"main.bin": content["main.bin"]}),
            ("a file is short", good, {**whole, "main.bin": "main fil"}),
            ("a file is long", good, {**whole, "main.bin": "main file "}),
            ("a file is damaged", good, {**whole, "main.bin": "Main file"}),
            ("a file is a folder", good, {**whole, "main.bin": None}),
            ("there are more files", good, {**whole, "mine.txt": "mine"}),
            ("only the receipt", good, {}),
            ("nothing", None, {}),
        ]
        for name, text, files in variants:
            with TemporaryDirectory() as temporary:
                folder = Path(temporary) / "model"
                for path, inside in files.items():
                    target = folder / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if inside is None:
                        target.mkdir()
                    else:
                        target.write_bytes(inside.encode())
                if text is not None:
                    folder.mkdir(exist_ok=True)
                    (folder / RECEIPT).write_bytes(text.encode())
                cases.append(
                    {
                        "kind": "speech" if model is speech_model else "translation",
                        "name": name,
                        "receipt": text,
                        "files": files,
                        "state": state(model, folder),
                    }
                )
    return cases


def without(receipt: dict[str, Any], name: str) -> str:
    return json.dumps({key: value for key, value in receipt.items() if key != name})


def receipts() -> dict[str, Any]:
    speech, translation = specs()
    return {
        "written": [
            [model.model_id, source, written(model, source)]
            for model in (*speech, *translation)
            for source in ("huggingface", "hf_mirror")
        ],
        "content": {"main.bin": "main file", "more/second.txt": "second"},
        "folders": folders(),
    }


def runtimes() -> dict[str, Any]:
    from puripuly_heart.core.local_translation import gpu_package

    tree = {"b.dll": "b", "a/z.txt": "z", "a.txt": "a", "a-b.txt": "ab", "B.dll2": "", "é.txt": "e"}
    with TemporaryDirectory() as temporary:
        for path, text in tree.items():
            target = Path(temporary) / path
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(text.encode())
        digest = gpu_package.tree_sha256(Path(temporary))

    needed = sorted(gpu_package.COMMON_REQUIRED_FILES) + ["ggml-cuda.dll"]
    more = {
        "only what is needed": [],
        "more processors and tools": ["ggml-cpu-haswell.dll", "llama-bench.exe", "README.md"],
        "another backend": ["ggml-vulkan.dll"],
        "a folder": ["licenses/"],
        "a file in a folder": ["bin/readme.txt"],
        "a way out": ["../llama.dll"],
        "a way out for Windows": ["..\\llama.dll"],
        "from the root": ["/llama.dll"],
        "a drive": ["C:llama.dll"],
        "a parent": [".."],
        "a model": ["tiny.GGUF"],
        "a projector": ["MMPROJ-tiny.bin"],
        "twice": ["LLAMA.dll"],
        "a processor twice": ["ggml-cpu-zen4.dll", "ggml-cpu-ZEN4.dll"],
    }
    archives = [(name, needed + names) for name, names in more.items()]
    archives.append(("a file is missing", needed[1:]))
    archives.append(("the backend is missing", needed[:-1]))
    archives.append(("in capitals", [name.upper() for name in needed]))
    cases = []
    for name, names in archives:
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as archive:
            for member in names:
                info = zipfile.ZipInfo("x")
                info.filename = member
                archive.writestr(info, member)
        packed.seek(0)
        with TemporaryDirectory() as temporary:
            try:
                taken = gpu_package.extract_llama(packed, Path(temporary), "ggml-cuda.dll")
                result = sorted(record["path"] for record in taken)
            except RuntimeError:
                result = None
        cases.append({"name": name, "members": names, "taken": result})
    return {"tree": tree, "tree_sha256": digest, "archives": cases}


def exported() -> dict[str, str]:
    return {
        f"{name}.json": json.dumps(value(), ensure_ascii=False, indent=2) + "\n"
        for name, value in (("catalog", catalog), ("receipts", receipts), ("runtimes", runtimes))
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    different = []
    for name, content in exported().items():
        path = VALUES / name
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                different.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
    if different:
        print("differs:", ", ".join(different))
    return bool(different)


if __name__ == "__main__":
    sys.exit(main())
