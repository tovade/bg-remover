//! What the hardware benchmark records about the PC: Windows version, CPU, RAM and power status.
//! Nothing that identifies the person or the machine (no user name, PC name or paths).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowsVersion {
    /// "Windows 11 Pro".
    pub name: String,
    /// "24H2".
    pub release: Option<String>,
    /// "26100.2605".
    pub build: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cpu {
    pub name: String,
    pub cores: u32,
    pub threads: u32,
    /// Hybrid CPUs (Intel 12th gen and later, some Snapdragon): performance and efficient cores.
    pub performance_cores: Option<u32>,
    pub efficient_cores: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Power {
    PluggedIn,
    /// Laptops slow down a lot on battery: results from such a run are not comparable.
    OnBattery,
    /// A desktop.
    NoBattery,
    Unknown,
}

impl Power {
    pub fn label(self) -> &'static str {
        match self {
            Power::PluggedIn => "plugged in",
            Power::OnBattery => "ON BATTERY",
            Power::NoBattery => "no battery (desktop)",
            Power::Unknown => "unknown",
        }
    }
}

#[cfg(windows)]
mod imp {
    use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows::Win32::System::Registry::{HKEY_LOCAL_MACHINE, REG_ROUTINE_FLAGS, RRF_RT_REG_DWORD, RRF_RT_REG_SZ, RegGetValueW};
    use windows::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, GlobalMemoryStatusEx, MEMORYSTATUSEX, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows::Win32::System::Threading::GetCurrentProcess;
    use windows::core::{HSTRING, PCWSTR};

    use super::{Cpu, Power, WindowsVersion};

    fn reg_raw(key: &str, value: &str, flags: REG_ROUTINE_FLAGS, buf: &mut [u8]) -> Option<usize> {
        let (key, value) = (HSTRING::from(key), HSTRING::from(value));
        let mut size = buf.len() as u32;
        unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                PCWSTR(key.as_ptr()),
                PCWSTR(value.as_ptr()),
                flags,
                None,
                Some(buf.as_mut_ptr().cast()),
                Some(&mut size),
            )
        }
        .ok()
        .ok()?;
        Some(size as usize)
    }

    fn reg_string(key: &str, value: &str) -> Option<String> {
        let mut buf = vec![0u8; 1024];
        let n = reg_raw(key, value, RRF_RT_REG_SZ, &mut buf)?;
        let wide: Vec<u16> = buf[..n].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let len = wide.iter().position(|&c| c == 0).unwrap_or(wide.len());
        Some(String::from_utf16_lossy(&wide[..len]).trim().to_string()).filter(|s| !s.is_empty())
    }

    fn reg_dword(key: &str, value: &str) -> Option<u32> {
        let mut buf = [0u8; 4];
        reg_raw(key, value, RRF_RT_REG_DWORD, &mut buf)?;
        Some(u32::from_le_bytes(buf))
    }

    pub fn windows() -> WindowsVersion {
        const KEY: &str = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion";
        let build = reg_string(KEY, "CurrentBuildNumber").unwrap_or_default();
        let mut name = reg_string(KEY, "ProductName").unwrap_or_else(|| "Windows".into());
        // Windows 11 still calls itself "Windows 10" here; build 22000 is the first Windows 11.
        if build.parse::<u32>().is_ok_and(|b| b >= 22000) {
            name = name.replace("Windows 10", "Windows 11");
        }
        let build = match reg_dword(KEY, "UBR") {
            Some(ubr) => format!("{build}.{ubr}"),
            None => build,
        };
        WindowsVersion { name, release: reg_string(KEY, "DisplayVersion"), build }
    }

    pub fn cpu() -> Cpu {
        let name = reg_string(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString")
            .unwrap_or_else(|| "unknown CPU".into());
        // One record per physical core; its mask has a bit per hardware thread.
        let mut len = 0u32;
        let _ = unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, None, &mut len) };
        let mut buf = vec![0u64; (len as usize).div_ceil(8)];
        let mut classes = Vec::new();
        let mut threads = 0;
        let ptr = buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
        if unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, Some(ptr), &mut len) }.is_ok() {
            let mut offset = 0usize;
            while offset < len as usize {
                let rec = unsafe { &*((buf.as_ptr() as *const u8).add(offset) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) };
                let core = unsafe { rec.Anonymous.Processor };
                let group_count = (core.GroupCount as usize).max(1);
                let masks = unsafe { std::slice::from_raw_parts(core.GroupMask.as_ptr(), group_count) };
                threads += masks.iter().map(|g| g.Mask.count_ones()).sum::<u32>();
                classes.push(core.EfficiencyClass);
                offset += rec.Size as usize;
                if rec.Size == 0 {
                    break;
                }
            }
        }
        let cores = classes.len() as u32;
        let threads = if threads == 0 {
            std::thread::available_parallelism().map_or(0, |n| n.get() as u32)
        } else {
            threads
        };
        // Hybrid CPUs give performance cores a higher efficiency class than the efficient ones.
        let top = classes.iter().copied().max().unwrap_or(0);
        let hybrid = classes.iter().any(|&c| c != top);
        let performance = classes.iter().filter(|&&c| c == top).count() as u32;
        Cpu {
            name,
            cores,
            threads,
            performance_cores: hybrid.then_some(performance),
            efficient_cores: hybrid.then_some(cores - performance),
        }
    }

    pub fn ram_mb() -> u64 {
        let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
        unsafe { GlobalMemoryStatusEx(&mut m) }.map_or(0, |_| m.ullTotalPhys / (1024 * 1024))
    }

    pub fn power() -> Power {
        let mut s = SYSTEM_POWER_STATUS::default();
        if unsafe { GetSystemPowerStatus(&mut s) }.is_err() {
            return Power::Unknown;
        }
        match (s.ACLineStatus, s.BatteryFlag) {
            (_, 128) => Power::NoBattery, // "no system battery"
            (1, _) => Power::PluggedIn,
            (0, _) => Power::OnBattery,
            _ => Power::Unknown,
        }
    }

    /// The most RAM this process has used so far (peak working set), in MB.
    pub fn peak_ram_mb() -> Option<u64> {
        let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
        unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) }.ok()?;
        Some(c.PeakWorkingSetSize as u64 / (1024 * 1024))
    }
}

#[cfg(not(windows))]
mod imp {
    use super::{Cpu, Power, WindowsVersion};

    pub fn windows() -> WindowsVersion {
        WindowsVersion { name: std::env::consts::OS.into(), release: None, build: String::new() }
    }

    pub fn cpu() -> Cpu {
        let threads = std::thread::available_parallelism().map_or(0, |n| n.get() as u32);
        Cpu { name: "unknown CPU".into(), cores: 0, threads, performance_cores: None, efficient_cores: None }
    }

    pub fn ram_mb() -> u64 {
        0
    }

    pub fn power() -> Power {
        Power::Unknown
    }

    pub fn peak_ram_mb() -> Option<u64> {
        None
    }
}

pub use imp::{cpu, peak_ram_mb, power, ram_mb, windows};

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(windows)]
    fn reads_this_pc() {
        let (w, c) = (super::windows(), super::cpu());
        eprintln!("{w:?}\n{c:?}\nRAM {} MB, power {:?}", super::ram_mb(), super::power());
        assert!(w.name.starts_with("Windows") && !w.build.is_empty());
        assert!(c.cores > 0 && c.threads >= c.cores && c.name != "unknown CPU");
        assert!(super::ram_mb() > 1024);
        assert!(super::peak_ram_mb().unwrap() > 0);
    }
}
