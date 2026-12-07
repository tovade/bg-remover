//! The PC's graphics adapters, as DirectML numbers them (DXGI enumeration order).

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Adapter {
    /// Position in DXGI's list: DirectML's `device_id`. Can change when drivers or hardware change.
    pub index: u32,
    pub name: String,
    /// Stable for as long as the adapter is installed: what settings store.
    pub luid: String,
    pub vram_mb: u64,
    /// "Microsoft Basic Render Driver" and similar: no real GPU.
    pub software: bool,
}

#[cfg(windows)]
mod imp {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND,
        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIFactory1, IDXGIFactory6,
    };
    use windows::core::Interface;

    use super::Adapter;

    fn describe(index: u32, desc: &DXGI_ADAPTER_DESC1) -> Adapter {
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Adapter {
            index,
            name: String::from_utf16_lossy(&desc.Description[..len]),
            luid: format!("{:08x}-{:08x}", desc.AdapterLuid.HighPart as u32, desc.AdapterLuid.LowPart),
            vram_mb: desc.DedicatedVideoMemory as u64 / (1024 * 1024),
            software: desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        }
    }

    pub fn adapters() -> Vec<Adapter> {
        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for i in 0.. {
            match unsafe { factory.EnumAdapters1(i) } {
                Ok(a) => {
                    if let Ok(desc) = unsafe { a.GetDesc1() } {
                        out.push(describe(i, &desc));
                    }
                }
                Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(_) => break,
            }
        }
        out
    }

    /// The adapter Windows picks for "high performance" (what DirectML uses in Automatic mode).
    pub fn high_performance() -> Option<Adapter> {
        let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }.ok()?;
        let f6: IDXGIFactory6 = factory.cast().ok()?;
        let a: IDXGIAdapter1 = unsafe { f6.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) }.ok()?;
        let desc = unsafe { a.GetDesc1() }.ok()?;
        let luid = describe(0, &desc).luid;
        adapters().into_iter().find(|x| x.luid == luid)
    }
}

#[cfg(not(windows))]
mod imp {
    use super::Adapter;

    pub fn adapters() -> Vec<Adapter> {
        Vec::new()
    }

    pub fn high_performance() -> Option<Adapter> {
        None
    }
}

pub use imp::{adapters, high_performance};

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(windows)]
    fn lists_at_least_one_adapter() {
        let list = super::adapters();
        eprintln!("{list:#?}");
        assert!(!list.is_empty());
        assert!(list.iter().all(|a| a.luid.len() == 17));
    }
}
