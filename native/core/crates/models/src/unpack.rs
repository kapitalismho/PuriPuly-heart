use std::collections::BTreeSet;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use zip::ZipArchive;

use crate::catalog::Unpack;
use crate::problem::Problem;
use crate::transfer::pour;
use crate::work::Stop;

const LLAMA_FILES: [&str; 10] = [
    "ggml-base.dll",
    "ggml-cpu-x64.dll",
    "ggml.dll",
    "libomp.dll",
    "license-llvm-openmp",
    "llama-common.dll",
    "llama-server-impl.dll",
    "llama-server.exe",
    "llama.dll",
    "mtmd.dll",
];

pub(crate) fn unpack(
    archive: &Path,
    rule: Unpack,
    into: &Path,
    stop: &Stop,
) -> Result<(), Problem> {
    let mut archive = ZipArchive::new(File::open(archive)?)?;
    match rule {
        Unpack::Named(members) => {
            for (member, output) in members {
                write(archive.by_name(member)?, &into.join(output), stop)?;
            }
            Ok(())
        }
        Unpack::Llama { backend } => {
            let mut missing: BTreeSet<_> = LLAMA_FILES.into_iter().chain([backend]).collect();
            let mut taken = BTreeSet::new();
            for index in 0..archive.len() {
                let member = archive.by_index(index)?;
                if member.is_dir() {
                    continue;
                }
                let name = member.name()?.into_owned();
                let lowered = name.to_lowercase();
                if name.is_empty() || name == ".." || name.contains(['/', '\\', ':']) {
                    return Err(Problem::Archive(format!("unsafe member {name}")));
                }
                if lowered.ends_with(".gguf") || lowered.contains("mmproj") {
                    return Err(Problem::Archive(format!("holds the model {name}")));
                }
                let processor = lowered.starts_with("ggml-cpu-") && lowered.ends_with(".dll");
                if !missing.remove(lowered.as_str()) && !processor && !taken.contains(&lowered) {
                    continue;
                }
                if !taken.insert(lowered) {
                    return Err(Problem::Archive(format!("holds {name} twice")));
                }
                write(member, &into.join(name), stop)?;
            }
            if missing.is_empty() {
                Ok(())
            } else {
                Err(Problem::Archive(format!("lacks {missing:?}")))
            }
        }
    }
}

fn write(mut member: impl Read, path: &Path, stop: &Stop) -> Result<(), Problem> {
    let mut file = File::create_new(path)?;
    pour(&mut member, stop, |piece| Ok(file.write_all(piece)?))?;
    Ok(file.sync_all()?)
}
