import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_package(directory: Path, receipt: dict) -> dict:
    files = sorted(directory.iterdir(), key=lambda path: path.name)
    if len(files) != receipt["root_flat_file_count"] or any(not path.is_file() for path in files):
        raise ValueError(f"expected a complete, flat official package: {directory}")
    index = hashlib.sha256()
    selected = receipt["selected_files"]
    for path in files:
        size = path.stat().st_size
        sha256 = digest(path)
        if path.name in selected and selected[path.name] != {"size_bytes": size, "sha256": sha256}:
            raise ValueError(f"package member differs from pin: {path}")
        index.update(f"{sha256} {size} {path.name}\n".encode("utf-8"))
    if index.hexdigest() != receipt["file_index_sha256"]:
        raise ValueError(f"complete package digest differs from pin: {directory}")
    return {"path": str(directory / "llama-server.exe"), "sha256": selected["llama-server.exe"]["sha256"]}


def verify_model(directory: Path, receipt: dict) -> dict:
    path = directory / receipt["filename"]
    if path.stat().st_size != receipt["size_bytes"] or digest(path) != receipt["sha256"]:
        raise ValueError(f"model size or SHA-256 differs from pin: {path}")
    return {"path": str(path), "sha256": receipt["sha256"], "size_bytes": receipt["size_bytes"]}


def verify_install(directory: Path, receipt: dict, filenames: list[str]) -> dict:
    path = directory / "installed-manifest.json"
    raw = path.read_bytes()
    expected = {
        "manifest_version": 1,
        "model_id": receipt["model_id"],
        "repo_id": receipt["repo_id"],
        "revision": receipt["revision"],
        "files": filenames,
    }
    observed = json.loads(raw)
    if not isinstance(observed, dict) or any(observed.get(key) != value for key, value in expected.items()):
        raise ValueError(f"managed install identity differs from pin: {path}")
    return {"manifest_path": str(path), "manifest_sha256": hashlib.sha256(raw).hexdigest()}


def prepare(args: argparse.Namespace) -> None:
    if sys.version_info[:2] != (3, 14):
        raise ValueError("run with the Python 3.14 interpreter intended for the experiment")
    runtime_root = args.runtime_root.resolve(strict=True)
    e4b = args.e4b_dir.resolve(strict=True)
    gemma26b = args.gemma26b_dir.resolve(strict=True)
    out = args.out.parent.resolve(strict=True) / args.out.name
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"output already exists: {out}")
    if any(out.is_relative_to(root) for root in (HERE.parents[1], runtime_root, e4b, gemma26b)):
        raise ValueError("write the private manifest outside the checkout and asset directories")

    pins = json.loads((HERE / "prerequisites.json").read_text(encoding="utf-8"))
    runtimes = {
        build: {
            backend: verify_package(runtime_root / build / backend, package["layout"])
            for backend, package in release["packages"].items()
        }
        for build, release in pins["runtimes"].items()
    }
    model_pins = pins["models"]
    models = {}
    for directory, keys in ((e4b, ("e4b", "e4b_draft")), (gemma26b, ("gemma26b",))):
        target = keys[0]
        install = verify_install(directory, model_pins[target], [model_pins[key]["filename"] for key in keys])
        models.update((key, verify_model(directory, model_pins[key])) for key in keys)
        models[target].update(install)

    manifest = {
        "schema_version": 1,
        "python": {"path": sys.executable, "version": platform.python_version()},
        "runtimes": runtimes,
        "models": models,
    }
    with out.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify #541 local assets offline and write a new private manifest.",
        epilog="Use the manifest with either runner's --manifest. For the managed app, place the "
        "manifest on the same hardlink-capable volume as the model it will stage.",
    )
    parser.add_argument("--runtime-root", type=Path, required=True, help="full official packages at <build>/<backend>/")
    parser.add_argument("--e4b-dir", type=Path, required=True, help="managed E4B directory containing target and draft")
    parser.add_argument("--gemma26b-dir", type=Path, required=True, help="managed 26B directory containing target")
    parser.add_argument("--out", type=Path, required=True, help="new local JSON file in an existing directory outside the checkout and inputs")
    args = parser.parse_args()
    try:
        prepare(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"prepare_manifest: {error}\n")


if __name__ == "__main__":
    main()
