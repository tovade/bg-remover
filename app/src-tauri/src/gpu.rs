//! The PC's graphics adapters, as DirectML numbers them (DXGI enumeration order).

use serde::{Deserialize, Serialize};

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

/// What the hardware benchmark records about an adapter (more than Settings needs, and slower to get).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterDetails {
    pub index: u32,
    pub name: String,
    /// PCI vendor: 0x10de NVIDIA, 0x1002 AMD, 0x8086 Intel, 0x1414 Microsoft.
    pub vendor_id: String,
    pub dedicated_mb: u64,
    /// System RAM the adapter may borrow.
    pub shared_mb: u64,
    /// The user-mode driver version, as Device Manager shows it.
    pub driver: Option<String>,
    /// Shares the PC's RAM instead of having its own (D3D12's UMA flag): integrated graphics.
    /// `None` when Direct3D 12 could not open the adapter.
    pub integrated: Option<bool>,
    pub software: bool,
    /// The adapter Windows hands out for "high performance": what Automatic runs on.
    pub high_performance: bool,
}

#[cfg(windows)]
mod imp {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_DATA_ARCHITECTURE, D3D12CreateDevice, ID3D12Device,
    };
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND,
        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
        DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter1, IDXGIAdapter3, IDXGIDevice, IDXGIFactory1, IDXGIFactory6,
    };
    use windows::core::Interface;

    use super::{Adapter, AdapterDetails};

    fn each_adapter(mut f: impl FnMut(u32, &IDXGIAdapter1, &DXGI_ADAPTER_DESC1)) {
        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else { return };
        for i in 0.. {
            match unsafe { factory.EnumAdapters1(i) } {
                Ok(a) => {
                    if let Ok(desc) = unsafe { a.GetDesc1() } {
                        f(i, &a, &desc);
                    }
                }
                Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(_) => break,
            }
        }
    }

    pub fn details() -> Vec<AdapterDetails> {
        let fast = high_performance().map(|a| a.luid);
        let mut out = Vec::new();
        each_adapter(|i, a, desc| {
            let basic = describe(i, desc);
            // The UMD version comes back as four 16-bit parts, e.g. 32.0.15.8180.
            let driver = unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok().map(|v| {
                let v = v as u64;
                format!("{}.{}.{}.{}", v >> 48, (v >> 32) & 0xffff, (v >> 16) & 0xffff, v & 0xffff)
            });
            out.push(AdapterDetails {
                index: i,
                vendor_id: format!("0x{:04x}", desc.VendorId),
                dedicated_mb: desc.DedicatedVideoMemory as u64 / (1024 * 1024),
                shared_mb: desc.SharedSystemMemory as u64 / (1024 * 1024),
                driver,
                integrated: if basic.software { None } else { uma(a) },
                software: basic.software,
                high_performance: fast.as_deref() == Some(basic.luid.as_str()),
                name: basic.name,
            });
        });
        out
    }

    /// Whether the adapter shares system memory. A dedicated-VRAM threshold would get AMD APUs wrong:
    /// they report a BIOS carve-out of 0.5–4 GB as "dedicated".
    fn uma(adapter: &IDXGIAdapter1) -> Option<bool> {
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }.ok()?;
        let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE::default();
        unsafe {
            device?.CheckFeatureSupport(
                D3D12_FEATURE_ARCHITECTURE,
                &mut arch as *mut _ as *mut _,
                size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() as u32,
            )
        }
        .ok()?;
        Some(arch.UMA.as_bool())
    }

    /// Reads how much memory this process uses on one adapter (dedicated + shared), in MB.
    /// The probe is not `Send`: create it on the thread that polls it.
    pub fn memory_probe(luid: &str) -> Option<impl Fn() -> Option<u64>> {
        let mut found: Option<IDXGIAdapter3> = None;
        each_adapter(|i, a, desc| {
            if found.is_none() && describe(i, desc).luid == luid {
                found = a.cast().ok();
            }
        });
        let adapter = found?;
        Some(move || {
            let mut total = 0;
            for group in [DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL] {
                let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                unsafe { adapter.QueryVideoMemoryInfo(0, group, &mut info) }.ok()?;
                total += info.CurrentUsage;
            }
            Some(total / (1024 * 1024))
        })
    }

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
        let mut out = Vec::new();
        each_adapter(|i, _, desc| out.push(describe(i, desc)));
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
    use super::{Adapter, AdapterDetails};

    pub fn adapters() -> Vec<Adapter> {
        Vec::new()
    }

    pub fn high_performance() -> Option<Adapter> {
        None
    }

    pub fn details() -> Vec<AdapterDetails> {
        Vec::new()
    }

    pub fn memory_probe(_luid: &str) -> Option<impl Fn() -> Option<u64>> {
        None::<fn() -> Option<u64>>
    }
}

pub use imp::{adapters, details, high_performance, memory_probe};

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

    #[test]
    #[cfg(windows)]
    fn details_match_the_list() {
        let details = super::details();
        eprintln!("{details:#?}");
        assert_eq!(details.len(), super::adapters().len());
        let real: Vec<_> = details.iter().filter(|d| !d.software).collect();
        assert!(real.iter().all(|d| d.driver.is_some() && d.integrated.is_some()));
        assert!(details.iter().filter(|d| d.high_performance).count() <= 1);
        if let Some(d) = real.first() {
            let luid = &super::adapters()[d.index as usize].luid;
            let used = super::memory_probe(luid).expect("probe")();
            assert!(used.is_some());
        }
    }
}
