use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use puripuly_base::{Failure, FailureCategory};
use sha2::{Digest, Sha256};
use windows::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
use windows::core::w;

const LONGEST: usize = 256;

pub fn hash(salt: &str) -> Result<String, Failure> {
    let machine = machine_id().ok_or_else(|| {
        let category = FailureCategory::Configuration;
        let code = "hardware_fingerprint_unavailable";
        Failure::new("hardware_fingerprint", "read", code, category)
    })?;
    Ok(salted(salt, &machine))
}

pub fn salted(salt: &str, machine: &str) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(format!("{salt}{machine}")))
}

fn machine_id() -> Option<String> {
    let mut text = [0_u16; LONGEST];
    let mut bytes = u32::try_from(size_of_val(&text)).ok()?;
    unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            w!("SOFTWARE\\Microsoft\\Cryptography"),
            w!("MachineGuid"),
            RRF_RT_REG_SZ,
            None,
            Some(text.as_mut_ptr().cast()),
            Some(&raw mut bytes),
        )
    }
    .ok()
    .ok()?;
    let units = text.iter().position(|unit| *unit == 0)?;
    let machine = String::from_utf16(&text[..units]).ok()?;
    let machine = machine.trim();
    (!machine.is_empty()).then(|| machine.to_owned())
}
