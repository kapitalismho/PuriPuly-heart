#![windows_subsystem = "windows"]

mod measure;
mod nvidia;
mod window;

use puripuly_models::{Catalog, Item, Package};
use serde_json::{Value, json};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use window::{Window, message};

const PREFIX: &str = ".puripuly-asr-";
const PACKAGES: [Package; 3] = [Package::QwenGpu, Package::SpeechCuda, Package::LlamaCuda];

struct Report {
    file: File,
    since: Instant,
}

impl Report {
    fn ms(&self) -> f64 {
        self.since.elapsed().as_secs_f64() * 1000.0
    }

    fn failure(&self, error: &io::Error, block: Option<usize>) -> io::Result<()> {
        let code = error
            .get_ref()
            .map(|e| e.to_string())
            .filter(|s| s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'));
        self.event(json!({"error":code,"block":block,
            "kind":format!("{:?}",error.kind()),"os_code":error.raw_os_error()}))
    }

    fn event(&self, mut data: Value) -> io::Result<()> {
        data["ms"] = self.ms().into();
        let mut line = serde_json::to_vec(&data)?;
        line.push(b'\n');
        (&self.file).write_all(&line)
    }
}

fn clean(data: &Path, mut file: &File) -> io::Result<()> {
    let saved = file.sync_data();
    let mut result = fs::remove_dir_all(data);
    if result
        .as_ref()
        .is_err_and(|e| matches!(e.raw_os_error(), Some(32 | 5)))
    {
        std::thread::sleep(Duration::from_millis(250));
        result = fs::remove_dir_all(data);
    }
    writeln!(file, "{}", json!({"cleanup_complete":result.is_ok()}))?;
    file.sync_data()?;
    saved.and(result)
}

fn recover(root: &Path) -> Result<(), PathBuf> {
    for entry in fs::read_dir(root).map_err(|_| root.to_owned())? {
        let entry = entry.map_err(|_| root.to_owned())?;
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|s| s.strip_prefix(PREFIX)) else {
            continue;
        };
        if id.len() != 32 || !id.bytes().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        let data = entry.path();
        let result = root.join(format!("GeForce-{id}.jsonl"));
        let check = || -> io::Result<()> {
            for path in [&data, &result] {
                if path.symlink_metadata()?.file_attributes() & 0x400 != 0 {
                    return Err(io::Error::other("link"));
                }
            }
            let file = OpenOptions::new()
                .read(true)
                .append(true)
                .share_mode(0)
                .open(result)?;
            let mut lines = BufReader::new(&file).lines();
            if lines.next().transpose()?.as_deref() != Some(header(id).as_str()) {
                return Err(io::Error::other("unknown"));
            }
            for line in lines {
                if line? == r#"{"cleanup_complete":true}"# {
                    return Err(io::Error::other("already cleaned"));
                }
            }
            let marked = writeln!(&file, "{}", json!({"recovered_after_interruption":true}));
            clean(&data, &file).and(marked)
        };
        check().map_err(|_| data)?;
    }
    Ok(())
}

fn header(id: &str) -> String {
    json!({"geforce_asr":1,"run":id}).to_string()
}

fn size() -> u64 {
    let catalog = Catalog::default();
    PACKAGES
        .into_iter()
        .map(|package| match catalog.items[&package] {
            Item::Model(model) => model.bytes(),
            Item::Runtime(runtime) => runtime.archives.iter().map(|archive| archive.bytes).sum(),
        })
        .sum::<u64>()
        .div_ceil(1_000_000)
}

fn main() {
    let exe = std::env::current_exe().unwrap();
    let root = exe.parent().unwrap();
    let chinese = exe.file_stem().unwrap().to_string_lossy().ends_with("ZH");
    let tr = |ko, zh| if chinese { zh } else { ko };
    let leftover = |path: &Path| {
        message(
            &format!(
                "{}\n{}",
                tr(
                    "실행 중이거나 정리하지 못한 폴더입니다.",
                    "测试仍在运行或未能清理以下文件夹。"
                ),
                path.display()
            ),
            false,
        );
    };
    if let Err(path) = recover(root) {
        leftover(&path);
        return;
    }
    let prompt = format!(
        "{}\n{}\n\nQwen3-ASR 1.7B + CUDA + llama.cpp · ≤ {} MB\nHugging Face / hf-mirror.com / GitHub / files.pythonhosted.org\n\n{}",
        tr(
            "고정된 음성으로 CUDA와 Vulkan 속도를 비교합니다.",
            "使用固定音频比较 CUDA 与 Vulkan 的速度。"
        ),
        tr(
            "지원되는 PC에서는 llama.cpp의 CUDA 인식도 확인합니다. 번역 모델은 받지 않습니다.",
            "在支持的电脑上还会检查 llama.cpp 能否识别 CUDA 设备。不下载翻译模型。"
        ),
        size(),
        tr(
            "마이크를 사용하거나 결과를 전송하지 않습니다.\n종료 시 다운로드한 파일을 삭제합니다. 시작할까요?",
            "不使用麦克风，不上传结果。\n结束时将删除下载的文件。是否开始？"
        )
    );
    if !message(&prompt, true) {
        return;
    }
    let run = || -> io::Result<()> {
        let id = uuid::Uuid::new_v4().simple().to_string();
        let data = root.join(format!("{PREFIX}{id}"));
        let result = root.join(format!("GeForce-{id}.jsonl"));
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .share_mode(0)
            .open(&result)?;
        writeln!(file, "{}", header(&id))?;
        file.sync_data()?;
        let report = Report {
            file,
            since: Instant::now(),
        };
        let os = windows_registry::LOCAL_MACHINE
            .open(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion")
            .ok();
        report.event(json!({"version":env!("CARGO_PKG_VERSION"),"windows_build":os.and_then(|key|key.get_string("CurrentBuildNumber").ok())}))?;
        fs::create_dir(&data)?;
        let test = || -> io::Result<&'static str> {
            window::contain()?;
            let window = Window::open(tr("취소", "取消"))?;
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            runtime.block_on(measure::run(root, &data, &window, &report, chinese))
        };
        let outcome = test();
        let status = outcome.as_ref().copied().unwrap_or("failed");
        let saved = match &outcome {
            Err(error) => report.failure(error, None),
            Ok(_) => Ok(()),
        }
        .and_then(|_| report.event(json!({"status":status})));
        let cleaned = clean(&data, &report.file);
        drop(report);
        let remaining = cleaned.is_err() && data.exists();
        if remaining {
            leftover(&data);
        } else {
            cleaned?;
        }
        saved?;
        let reason = match status {
            "complete" => tr("측정 완료", "测试完成"),
            "incomplete" => tr("일부 검사만 완료했습니다.", "仅完成部分测试。"),
            "cancelled" | "closed" => tr("측정을 중단했습니다.", "测试已停止。"),
            _ => tr("측정 중 오류가 발생했습니다.", "测试出错。"),
        };
        if status != "closed" || remaining {
            message(
                &format!(
                    "{reason}\n{}\n\n{}",
                    tr("아래 파일 하나만 보내 주세요.", "请仅发送以下文件。"),
                    result.display()
                ),
                false,
            );
        }
        Ok(())
    };
    if run().is_err() {
        message(
            tr(
                "결과를 저장할 수 없습니다. 쓰기 권한과 여유 공간을 확인하세요.",
                "无法保存结果。请检查写入权限及可用空间。",
            ),
            false,
        );
    }
}
