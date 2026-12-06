//! Unprivileged always-on telemetry, `10 s` safety/schedule loop, opt-in OC with rollback,
//! and hybrid autotuner (`crates/tominer-hwmon`).

pub mod adl2;
pub mod amdgpu_sysfs;
pub mod nvapi;
pub mod nvml;
pub mod nvml_memlock;
pub mod oc;
pub mod safety_loop;
pub mod sampler;

/// Compile-time embedded Schema v1 offline OC preset catalog from workspace root `presets.toml`.
pub const EMBEDDED_PRESETS_TOML: &str = include_str!("../../../presets.toml");

/// Dynamically loads a system/vendor shared library while preventing Windows DLL search-order
/// hijacking.
///
/// On Windows, bare DLL filenames are restricted strictly to `System32`
/// (`LOAD_LIBRARY_SEARCH_SYSTEM32`); explicit paths restrict dependent resolution to the DLL's
/// own directory and `System32` (`LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32`).
///
/// # Safety
/// Same as [`libloading::Library::new`]: the target library's loader initialization routines
/// (`DllMain` / ELF constructors) must be safe to execute.
pub(crate) unsafe fn load_system_library(
    path: &str,
) -> Result<libloading::Library, libloading::Error> {
    #[cfg(windows)]
    {
        const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
        let is_bare_name = std::path::Path::new(path).components().count() == 1
            && !path.contains('/')
            && !path.contains('\\');
        let flags = if is_bare_name {
            LOAD_LIBRARY_SEARCH_SYSTEM32
        } else {
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32
        };
        libloading::os::windows::Library::load_with_flags(path, flags)
            .map(libloading::Library::from)
    }
    #[cfg(not(windows))]
    {
        libloading::Library::new(path)
    }
}

pub use oc::helper_ipc::{
    read_helper_frame, write_helper_frame, HelperFrameReader, OcHelperRequest, OcHelperResponse,
    PeerCredentials, DEFAULT_MAX_FRAME_READ_DURATION, HELPER_IPC_PROTOCOL_VERSION,
    HELPER_LEASE_SECS,
};
#[cfg(any(unix, windows))]
pub use oc::helper_ipc::OcHelperClient;
#[cfg(target_os = "linux")]
pub use oc::helper_ipc::extract_peer_credentials;
pub use oc::presets::{
    format_dry_run_table, resolve_oc_plans, CatalogSource, OcPlanSource, OcProfileSpec,
    PresetCatalog, PresetEntry, PresetTargetDevice, ResolvedGpuOcPlan,
};
pub use oc::rollback::{GpuBaselineSnapshot, OcController, OC_BASELINE_FILENAME};
pub use oc::tuner::{
    checkpoint_path, default_tuned_output_path, StepMeasurement, TuneAction, TuneCandidate,
    TuneCheckpoint, TuneConfig, TuneDeviceMetadata, TuneStage, TuneStateMachine,
    TunedProfileToml,
};
pub use oc::{
    DevicePin, GpuOcSpec, InProcessOcBackend, InProcessOcConfig, MockOcBackend, OcApplyResult,
    OcApplyStatus, OcBackend, OcError,
};
pub use safety_loop::{
    EmergencyShutdownTrigger, FanCommand, FanCommandReason, GpuSafetyPolicy, SafetyConfigError,
    SafetyLoop, SafetyTickOutcome, CONTROL_TICK_SECS, DEFAULT_FAN_MAX_PCT, DEFAULT_FAN_MIN_PCT,
    DEFAULT_TEMP_HYSTERESIS_C, FAN_DEADBAND_C, FAN_SLEW_STEP_PCT, STRICT_THERMAL_NULL_LATCH_TICKS,
};
pub use sampler::{
    GpuHardwareInfo, GpuSensorSampler, GpuTelemetrySnapshot, RigSensorSnapshot, SamplerConfig,
    TelemetryHealth, MAX_PLAUSIBLE_TEMP_C, MIN_PLAUSIBLE_TEMP_C, SAMPLER_POLL_INTERVAL,
    SAMPLER_THREAD_NAME,
};
