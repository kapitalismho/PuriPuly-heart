from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
GIB = 1024**3
LANGUAGE = "ko"


def tr(ko: str, zh: str) -> str:
    return zh if LANGUAGE == "zh-CN" else ko


class UnsafeWorkspace(Exception):
    pass


class Workspace:
    def __init__(self, bundle: Path, temp: Path):
        self.ticket = bundle / ".gpu-test-pending"
        self.temp = temp

    def create(self) -> Path:
        token = uuid.uuid4().hex
        with self.ticket.open("x", encoding="ascii") as file:
            file.write(token)
        folder = self.temp / f"PuriPulyGPU-{token}"
        folder.mkdir()
        (folder / ".owner").write_text(token, encoding="ascii")
        work = folder / "work"
        work.mkdir()
        return work

    @staticmethod
    def plain(path: Path) -> bool:
        try:
            info = path.lstat()
        except FileNotFoundError:
            return False
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise UnsafeWorkspace
        return True

    def cleanup(self) -> None:
        if not self.plain(self.ticket):
            return
        token = self.ticket.read_text(encoding="ascii")
        if re.fullmatch("[0-9a-f]{0,31}", token):
            self.ticket.unlink()
            return
        if not re.fullmatch("[0-9a-f]{32}", token):
            raise UnsafeWorkspace
        folder = self.temp / f"PuriPulyGPU-{token}"
        if self.plain(folder):
            marker = folder / ".owner"
            work = folder / "work"
            owned = self.plain(marker)
            if self.plain(work):
                if not owned or marker.read_text(encoding="ascii") != token:
                    raise UnsafeWorkspace
                shutil.rmtree(work)
            if any(p != marker for p in folder.iterdir()):
                raise UnsafeWorkspace
            if owned:
                if not token.startswith(marker.read_text(encoding="ascii")):
                    raise UnsafeWorkspace
                marker.unlink()
            folder.rmdir()
        self.ticket.unlink()


def environment(work: Path) -> dict[str, str]:
    system = Path(os.environ["SystemRoot"])
    env = {
        "SystemRoot": str(system),
        "WINDIR": str(system),
        "PATH": os.pathsep.join(map(str, (RUNTIME, system / "System32", system))),
        "PURIPULY_HEART_NATIVE_RUNTIME_ROOT": str(RUNTIME),
        "PURIPULY_HEART_NATIVE_RESOURCE_ROOT": str(ROOT / "app"),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }
    for key, name in {
        "USERPROFILE": "home",
        "HOME": "home",
        "LOCALAPPDATA": "local",
        "APPDATA": "roaming",
        "TEMP": "tmp",
        "TMP": "tmp",
        "HF_HOME": "hf",
        "XDG_CACHE_HOME": "cache",
    }.items():
        path = work / name
        path.mkdir(exist_ok=True)
        env[key] = str(path)
    return env


def _offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        host = args[1][0] if event == "socket.connect" else args[0]
        if host not in ("localhost", "127.0.0.1", "::1", None):
            raise PermissionError("offline")


async def discover(report: dict) -> None:
    import psutil

    from puripuly_heart.app.adapters.asr_worker_process import DefaultASRWorkerProcessFactory
    from puripuly_heart.core.gpu_devices import _driver_version, supports_cuda
    from puripuly_heart.core.local_translation.devices import gemma_device_choices
    from puripuly_heart.core.local_translation.runtime_profile import LLAMA_CPP_BUILD

    report.update(llama=LLAMA_CPP_BUILD, windows_build=sys.getwindowsversion().build)
    report["stage"] = "llm_discovery"
    llm = gemma_device_choices()
    report["stage"] = "asr_discovery"
    worker = await DefaultASRWorkerProcessFactory().start(mode="discovery")
    try:
        asr = await worker.discover()
    finally:
        await worker.close()
    report["stage"] = "match_adapter"
    matches = [
        (a, b)
        for a in asr
        for b in llm
        if a.description == b.display_name
        and sum(d.description == a.description for d in asr) == 1
        and sum(d.display_name == a.description for d in llm) == 1
    ]
    if not matches:
        raise RuntimeError("ambiguous_or_missing_adapter")

    def preference(pair):
        card = pair[0]
        return (
            supports_cuda(card.description, asr=False),
            supports_cuda(card.description, asr=True),
            card.description.startswith("NVIDIA"),
            card.memory_free_bytes,
        )

    a, b = max(matches, key=preference)
    name = a.description
    driver = _driver_version(name) or ""
    report.update(
        gpu=(
            name
            if re.fullmatch(
                r"NVIDIA GeForce RTX \d{4}(?: Ti)?(?: SUPER)?(?: Laptop GPU)?", name, re.I
            )
            else "other"
        ),
        driver=driver if re.fullmatch(r"\d+(?:\.\d+){3}", driver) else None,
        asr_cuda=supports_cuda(name, asr=True),
        llm_cuda=supports_cuda(name, asr=False),
        vram_free_mib=a.memory_free_bytes // 2**20,
        ram_available_mib=psutil.virtual_memory().available // 2**20,
    )
    Path("selection.json").write_text(
        json.dumps(
            {
                "BETA_ASR_DEVICE": a.device_id,
                "BETA_LLM_DEVICE": b.device_id,
                "BETA_LLM_NATIVE": b.native_id,
            }
        ),
        encoding="ascii",
    )


def _private_modules(process, engine: str, backend: str) -> bool:
    from puripuly_heart.config.paths import user_config_dir
    from puripuly_heart.core.local_asr import cuda_package as asr
    from puripuly_heart.core.local_translation import cuda_package as llm
    from puripuly_heart.core.local_translation.runtime_profile import (
        LLAMA_CPP_RUNTIME_DIRNAME,
        default_gemma_runtime_paths,
    )

    modules = [Path(entry.path) for entry in process.memory_maps()]
    if backend == "vulkan":
        base = RUNTIME if engine == "asr" else default_gemma_runtime_paths().vulkan_server.parent
        return base / "ggml-vulkan.dll" in modules and not any(
            m.name.lower() == "ggml-cuda.dll" for m in modules
        )
    if engine == "asr":
        family, package, major = "transcribe.cpp-0.6.0", asr.PACKAGE, "12"
    else:
        family, package, major = LLAMA_CPP_RUNTIME_DIRNAME, llm.PACKAGE, "13"
    base = user_config_dir() / family / "cuda" / package.version
    names = {
        "ggml-cuda.dll",
        f"cudart64_{major}.dll",
        f"cublas64_{major}.dll",
        f"cublasLt64_{major}.dll",
    }
    loaded = {
        p
        for p in modules
        if p.name.lower().startswith(("ggml-cuda", "cudart64_", "cublas64_", "cublaslt64_"))
    }
    return loaded == {base / name for name in names}


@contextmanager
def observe_engines(report: dict):
    import psutil

    from benchmarks.asr.resources import ResourceSampler, WorkerVRAM

    children = psutil.Process().children()
    (worker,) = [p for p in children if p.name().lower() == "puripulyheartasrworker.exe"]
    (server,) = [p for p in children if p.name().lower() == "llama-server.exe"]
    sampler = ResourceSampler(worker_pid=lambda: worker.pid)
    vram = WorkerVRAM(lambda: server.pid)
    try:
        yield
        report["stage"] = "dll_check"
        for engine, process in (("asr", worker), ("llm", server)):
            report[engine + "_private_dlls"] = _private_modules(
                process, engine, report[engine + "_backend"]
            )
    finally:
        vram.close()
        memory = sampler.close()
        report["sampled_process_tree_rss_bytes"] = memory["sampled_peak_tree_rss_bytes"]
        report["asr_sampled_vram_bytes"] = memory["worker_vram"]["sampled_peak_bytes"]
        report["llm_sampled_vram_bytes"] = vram.peak


def child(case: str, phase: str) -> int:
    if sys.stdin.readline().strip() != "start":
        return 1
    work = Path.cwd()
    if (
        Path(os.environ["LOCALAPPDATA"]).resolve() != work / "local"
        or Path(tempfile.gettempdir()).resolve() != work / "tmp"
    ):
        return 1
    logging.disable(logging.CRITICAL)
    report = {"case": case, "phase": phase, "stage": "startup"}
    try:
        if phase != "first":
            sys.addaudithook(_offline)
        if phase == "discover":
            asyncio.run(discover(report))
        else:
            from probe import run

            selection = json.loads(Path("selection.json").read_text(encoding="ascii"))
            for key in ("BETA_ASR_DEVICE", "BETA_LLM_DEVICE", "BETA_LLM_NATIVE"):
                os.environ[key] = selection[key]
            asyncio.run(run(case, phase, report))
        report["stage"] = "complete"
    except Exception as error:
        report["error"] = type(error).__name__
    Path("receipt.json").write_text(json.dumps(report, allow_nan=False), encoding="ascii")
    return int("error" in report)


def _wait_for_phase(proc, work: Path, phase: str) -> None:
    progress = work / "transfer.progress"
    previous = None
    while True:
        try:
            proc.wait(timeout=60 if phase == "discover" else 600)
            return
        except subprocess.TimeoutExpired:
            if phase != "first" or not progress.is_file():
                raise
            current = progress.stat().st_mtime_ns
            if current == previous:
                raise
            previous = current


def start_child(work: Path, case: str, phase: str) -> dict:
    from puripuly_heart.core.windows_process_ownership import WindowsKillOnCloseProcessJob

    output = work / "receipt.json"
    output.unlink(missing_ok=True)
    (work / "transfer.progress").unlink(missing_ok=True)
    proc = subprocess.Popen(
        [sys.executable, "-IB", "-u", "-m", "run", "--child", case, phase],
        cwd=work,
        env=environment(work),
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        job = WindowsKillOnCloseProcessJob()
        try:
            if not job.assign(proc.pid):
                raise OSError("job_assignment")
            proc.stdin.write(b"start\n")
            proc.stdin.close()
            _wait_for_phase(proc, work, phase)
        finally:
            job.close()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        proc.stdin.close()
    if not output.is_file():
        return {"phase": phase, "case": case, "error": "ChildExited", "stage": "startup"}
    result = json.loads(output.read_text(encoding="ascii"))
    if proc.returncode and "error" not in result:
        result["error"] = "ChildExited"
    return result


def matches_policy(info: dict, result: dict) -> bool:
    for engine in ("asr", "llm"):
        recovery = result["phase"] == "recovery"
        eligible = info[engine + "_cuda"]
        expected = "cuda" if eligible and not recovery else "vulkan"
        if (
            result[engine + "_backend"] != expected
            or not result[engine + "_private_dlls"]
            or (eligible and recovery and not result[engine + "_cuda_fallback"])
        ):
            return False
    return True


def run_checks(work: Path, report: dict) -> str:
    print(tr("GPU와 드라이버 확인 중…", "正在检查显卡和驱动程序…"))
    info = report["device"] = start_child(work, "hardware", "discover")
    if "error" in info:
        print(
            tr("GPU 확인 실패. 다운로드하지 않습니다.", "显卡检测失败，不会下载模型。"),
            info["stage"],
        )
        return "failed"
    print(info["gpu"], tr("드라이버", "驱动程序"), info["driver"] or "—")
    print(
        "ASR:",
        "CUDA 12.9" if info["asr_cuda"] else "Vulkan",
        "  LLM:",
        "CUDA 13.5" if info["llm_cuda"] else "Vulkan",
    )
    if not info["asr_cuda"] or not info["llm_cuda"]:
        print(
            tr(
                "두 엔진 모두 CUDA로 검사할 수 없습니다. 드라이버는 변경하지 않습니다.",
                "无法同时验证两个引擎的 CUDA。本工具不会更改驱动程序。",
            )
        )
    disk = shutil.disk_usage(work).free / GIB
    ram, vram = info["ram_available_mib"] / 1024, info["vram_free_mib"] / 1024
    print(
        tr("사용 가능 (GiB)", "可用空间 (GiB)"),
        f"RAM {ram:.1f} / VRAM {vram:.1f} / Disk {disk:.1f}",
    )
    if disk < 12 or ram < 6 or vram < 6:
        print(
            tr(
                "중단: 여유 디스크 12 GiB, RAM 및 VRAM 각 6 GiB가 필요합니다.",
                "已停止：需要至少 12 GiB 可用磁盘空间，内存和显存各需 6 GiB 可用空间。",
            )
        )
        return "insufficient_resources"
    print(
        tr(
            "1  기본: Qwen + Gemma E4B (최대 약 7.5 GB 다운로드)",
            "1  基础：Qwen + Gemma E4B（下载约 7.5 GB）",
        )
    )
    extended = disk >= 28 and ram >= 16 and vram >= 12
    if extended:
        print(
            tr(
                "2  전체: 기본 + Cohere + Gemma 26B (총 약 23.6 GB)",
                "2  完整：基础项目 + Cohere + Gemma 26B（共约 23.6 GB）",
            )
        )
    else:
        print(
            tr(
                "전체 검사에는 디스크 28 / RAM 16 / VRAM 12 GiB의 여유가 필요합니다.",
                "完整检测需要可用磁盘 28 GiB、内存 16 GiB、显存 12 GiB。",
            )
        )
    print(
        tr(
            "다운로드: Hugging Face, GitHub, PyPI 및 CDN. 검사 중에는 게임을 종료해 주세요.",
            "下载来源：HF Mirror、ModelScope、GitHub、PyPI 及其 CDN。请先关闭游戏。",
        )
    )
    mode = input(
        tr(
            "다운로드 및 검사에 동의하면 번호 입력 (Enter: 종료): ",
            "同意下载并检测请输入编号（直接回车退出）：",
        )
    ).strip()
    if mode != "1" and not (extended and mode == "2"):
        return "cancelled"
    results = report["checks"] = []
    for case in (("small", "large") if mode == "2" else ("small",)):
        print("Qwen + Gemma E4B" if case == "small" else "Cohere + Gemma 26B")
        for phase, label in (
            ("first", tr("설치 및 추론", "准备模型和运行推理")),
            ("reuse", tr("오프라인 재실행", "离线重启验证")),
            (
                "recovery",
                tr("CUDA 준비 실패 시 Vulkan 복구", "模拟 CUDA 准备失败并验证 Vulkan 回退"),
            ),
        ):
            if phase == "recovery" and not (info["asr_cuda"] or info["llm_cuda"]):
                continue
            print(label)
            result = start_child(work, case, phase)
            results.append(result)
            if "error" in result:
                print(tr("실패 단계:", "失败阶段："), result["stage"], result["error"])
                return "failed"
            result["passed"] = matches_policy(info, result)
            print(
                "ASR:",
                result["asr_backend"],
                "LLM:",
                result["llm_backend"],
                "OK" if result["passed"] else tr("확인 필요", "需要检查"),
            )
    if not all(result["passed"] for result in results):
        return "failed"
    return "passed" if info["asr_cuda"] and info["llm_cuda"] else "partial"


def main(clean_only: bool) -> int:
    from ctypes import wintypes

    print("PuriPuly GPU Beta  |  Windows x64")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    mutex = kernel.CreateMutexW(None, False, r"Local\PuriPulyGpuBeta")
    if not mutex or ctypes.get_last_error() == 183:
        if mutex:
            kernel.CloseHandle(mutex)
        print(tr("다른 검사 창이 열려 있는지 확인하세요.", "请检查是否已打开其他检测窗口。"))
        return 1
    workspace = Workspace(ROOT, Path(tempfile.gettempdir()).resolve())
    report = {"format": 1, "language": LANGUAGE, "status": "failed"}
    try:
        workspace.cleanup()
        if clean_only:
            print(tr("정리 완료. 결과 파일은 보존했습니다.", "清理完成。已保留结果文件。"))
            return 0
        print(
            tr(
                "설치·마이크·계정 없이 예제 음성과 문장으로 검사합니다. 결과는 자동 전송되지 않습니다.",
                "无需安装、麦克风或账号。仅使用内置示例音频和文本，不会自动上传结果。",
            )
        )
        print(
            tr(
                "Ctrl+C: 취소 후 정리. 창을 강제로 닫았다면 Cleanup.cmd를 실행하세요.",
                "按 Ctrl+C 取消并清理。若强行关闭窗口，请运行 Cleanup.cmd。",
            )
        )
        try:
            report["status"] = run_checks(workspace.create(), report)
        except KeyboardInterrupt, EOFError:
            report["status"] = "cancelled"
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            report["error"] = type(error).__name__
        finally:
            print(tr("임시 파일 정리 중…", "正在清理临时文件…"))
            try:
                workspace.cleanup()
                report["cleaned"] = True
            except OSError, UnsafeWorkspace, UnicodeError:
                report["cleaned"] = False
        labels = {
            "passed": tr("두 엔진 CUDA 검사 통과", "两个引擎的 CUDA 检测均通过"),
            "partial": tr(
                "일부만 검증됨: CUDA 두 엔진 검증 아님",
                "仅完成部分验证：未能同时验证两个 CUDA 引擎",
            ),
            "failed": tr("검사 실패", "检测失败"),
            "insufficient_resources": tr("여유 공간 부족", "可用资源不足"),
            "cancelled": tr("검사 취소", "检测已取消"),
        }
        print(labels[report["status"]])
        print(
            tr("정리 완료", "清理完成")
            if report["cleaned"]
            else tr("정리 미완료. Cleanup.cmd를 실행하세요.", "清理未完成，请运行 Cleanup.cmd。")
        )
        if report["status"] != "cancelled" or not report["cleaned"]:
            name = f"GPU-result-{uuid.uuid4().hex[:8]}.json"
            with (ROOT / name).open("x", encoding="utf-8") as output:
                json.dump(report, output, indent=2, allow_nan=False)
            print(tr("이 파일만 공유하세요:", "请仅分享此文件："), name)
        return 0 if report["cleaned"] and report["status"] in {"passed", "cancelled"} else 1
    finally:
        kernel.CloseHandle(mutex)


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    sys.modules["run"] = sys.modules[__name__]
    LANGUAGE = (ROOT / "language.txt").read_text(encoding="utf-8").strip()
    if sys.argv[1:2] == ["--child"]:
        sys.exit(child(*sys.argv[2:]))
    try:
        code = main(sys.argv[1:] == ["--cleanup"])
    except UnsafeWorkspace, OSError, UnicodeError:
        print(
            tr(
                "폴더 권한이나 정리 표시를 확인하세요. 다른 파일은 삭제하지 마세요.",
                "请检查文件夹权限或清理标记。不要删除其他文件。",
            )
        )
        code = 1
    try:
        input(tr("Enter를 누르면 종료합니다.", "按回车键退出。"))
    except EOFError, KeyboardInterrupt:
        pass
    sys.exit(code)
