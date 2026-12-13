//! `config.toml` schema loader, discovery, and deterministic `init-config` renderer.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::{redact_proxy_uri, ConfigError};

/// Supported `config.toml` schema version.
pub const TOML_SCHEMA_VERSION: u32 = 1;

/// Top-level `config.toml` document.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlConfig {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub pool: TomlPoolConfig,
    #[serde(default)]
    pub network: TomlNetworkConfig,
    #[serde(default)]
    pub api: TomlApiConfig,
    #[serde(default)]
    pub tuning: TomlTuningConfig,
    #[serde(default)]
    pub gpu: Vec<TomlGpuConfig>,
}

const fn default_schema_version() -> u32 {
    TOML_SCHEMA_VERSION
}

/// `[pool]` table in `config.toml`.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlPoolConfig {
    pub urls: Option<Vec<String>>,
    pub user: Option<String>,
    pub worker: Option<String>,
    pub password: Option<String>,
    pub legacy_auth: Option<bool>,
    pub proof_encoding: Option<String>,
    pub job_timeout_secs: Option<u64>,
    pub keepalive: Option<bool>,
    pub send_stales: Option<bool>,
    pub give_up_limit: Option<u32>,
    pub retry_time: Option<String>,
    pub main_pool_reconnect: Option<String>,
    pub report_stats: Option<bool>,
    pub max_rejects: Option<u32>,
    pub max_difficulty: Option<f64>,
    pub diff_factor: Option<f64>,
}

impl fmt::Debug for TomlPoolConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TomlPoolConfig")
            .field("urls", &self.urls)
            .field("user", &self.user)
            .field("worker", &self.worker)
            .field("password", &self.password.as_ref().map(|_| "[REDACTED]"))
            .field("legacy_auth", &self.legacy_auth)
            .field("proof_encoding", &self.proof_encoding)
            .field("job_timeout_secs", &self.job_timeout_secs)
            .field("keepalive", &self.keepalive)
            .field("send_stales", &self.send_stales)
            .field("give_up_limit", &self.give_up_limit)
            .field("retry_time", &self.retry_time)
            .field("main_pool_reconnect", &self.main_pool_reconnect)
            .field("report_stats", &self.report_stats)
            .field("max_rejects", &self.max_rejects)
            .field("max_difficulty", &self.max_difficulty)
            .field("diff_factor", &self.diff_factor)
            .finish()
    }
}

/// `[network]` table in `config.toml`.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlNetworkConfig {
    pub dns_over_https: Option<String>,
    pub doh_urls: Option<Vec<String>>,
    pub proxy: Option<String>,
    pub proxy_user: Option<String>,
    pub proxy_pass: Option<String>,
    pub proxy_dns: Option<String>,
}

impl fmt::Debug for TomlNetworkConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TomlNetworkConfig")
            .field("dns_over_https", &self.dns_over_https)
            .field("doh_urls", &self.doh_urls)
            .field("proxy", &self.proxy.as_deref().map(redact_proxy_uri))
            .field("proxy_user", &self.proxy_user)
            .field(
                "proxy_pass",
                &self.proxy_pass.as_ref().map(|_| "[REDACTED]"),
            )
            .field("proxy_dns", &self.proxy_dns)
            .finish()
    }
}

/// `[api]` table in `config.toml`.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlApiConfig {
    pub bind: Option<String>,
    pub key: Option<String>,
    pub control: Option<Vec<String>>,
    pub state_dir: Option<PathBuf>,
    pub stats_html: Option<bool>,
}

impl fmt::Debug for TomlApiConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TomlApiConfig")
            .field("bind", &self.bind)
            .field("key", &self.key.as_ref().map(|_| "[REDACTED]"))
            .field("control", &self.control)
            .field("state_dir", &self.state_dir)
            .field("stats_html", &self.stats_html)
            .finish()
    }
}

/// `[tuning.logging]` table in `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlLoggingConfig {
    pub level: Option<String>,
    pub format: Option<String>,
    pub file: Option<PathBuf>,
    pub append: Option<bool>,
    pub max_size_mb: Option<u32>,
    pub max_files: Option<u32>,
    pub rotation: Option<String>,
    pub no_tips: Option<bool>,
    pub no_color: Option<bool>,
}

/// `[tuning]` table in `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlTuningConfig {
    pub devices: Option<String>,
    pub disable_gpu_amd: Option<bool>,
    pub disable_gpu_nvidia: Option<bool>,
    pub isolate_gpus: Option<bool>,
    pub enable_workers_ramp_up: Option<bool>,
    pub dry_run: Option<bool>,
    pub status_interval_secs: Option<u64>,
    pub timezone: Option<String>,
    pub oc_profile: Option<String>,
    pub oc_config: Option<PathBuf>,
    pub oc_dry_run: Option<bool>,
    pub oc_helper_socket: Option<PathBuf>,
    pub gpu_core_delay_secs: Option<u64>,
    pub gpu_reset_oc: Option<bool>,
    pub tune_loss_pct: Option<f64>,
    pub strict_thermals: Option<bool>,
    pub shutdown_temperature_c: Option<u8>,
    pub gpu_sensors_disable: Option<bool>,
    pub startup_script: Option<PathBuf>,
    pub reboot_script: Option<PathBuf>,
    pub watchdog_script: Option<PathBuf>,
    pub vram_budget_mib: Option<u64>,
    pub devices_pci: Option<Vec<String>>,
    pub no_reset_on_exit: Option<bool>,
    pub iter_profile: Option<bool>,
    pub force_mclock_810: Option<bool>,
    #[serde(default)]
    pub logging: TomlLoggingConfig,
}

/// `[[gpu]]` per-card override table in `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlGpuConfig {
    pub id: Option<u32>,
    pub pci_bus_id: Option<String>,
    pub oc_profile: Option<String>,
    pub lcore_mhz: Option<u32>,
    pub lmem_mhz: Option<u32>,
    pub core_offset_mhz: Option<i32>,
    pub mem_offset_mhz: Option<i32>,
    pub vddc_offset_mv: Option<i32>,
    pub power_limit: Option<String>,
    pub fan_pct: Option<u8>,
    pub fan_target_c: Option<u8>,
    pub fan_min_pct: Option<u8>,
    pub fan_max_pct: Option<u8>,
    pub temp_stop_c: Option<u8>,
    pub temp_start_c: Option<u8>,
    pub schedule: Option<String>,
}

/// Loads and validates a `config.toml` file from disk.
pub fn load_toml_file(path: &Path) -> Result<TomlConfig, ConfigError> {
    let raw = fs::read_to_string(path).map_err(|e| ConfigError::TomlIo {
        path: path.to_path_buf(),
        detail: e.to_string(),
    })?;

    let cfg: TomlConfig = toml::from_str(&raw).map_err(|e| ConfigError::TomlParse {
        path: path.to_path_buf(),
        detail: e.to_string(),
    })?;

    if cfg.schema_version != TOML_SCHEMA_VERSION {
        return Err(ConfigError::TomlParse {
            path: path.to_path_buf(),
            detail: format!(
                "unsupported schema_version {} (expected {TOML_SCHEMA_VERSION})",
                cfg.schema_version
            ),
        });
    }

    Ok(cfg)
}

/// Loads an explicitly configured `config.toml` file when supplied via `-c`/`--config` or
/// `TOMINER_CONFIG`.
///
/// Implicit CWD (`<cwd>/config.toml`) auto-discovery is intentionally disabled so launching
/// `tominer` inside an untrusted or shared working directory can never hijack pool URLs,
/// wallets, scripts, or API control settings.
pub fn discover_config_toml(
    explicit: Option<&Path>,
    _cwd: &Path,
) -> Result<Option<(PathBuf, TomlConfig)>, ConfigError> {
    if let Some(path) = explicit {
        let cfg = load_toml_file(path)?;
        return Ok(Some((path.to_path_buf(), cfg)));
    }

    Ok(None)
}

/// Escapes a string as a valid quoted TOML basic string literal (preventing quote/newline injection).
fn toml_quote_string(value: &str) -> String {
    toml::Value::String(value.to_string()).to_string()
}

/// Renders an annotated, valid default `config.toml` for `tominer init-config`.
pub fn render_default_config_toml(
    url: Option<&str>,
    user: Option<&str>,
    worker: Option<&str>,
) -> String {
    let primary_url = toml_quote_string(url.unwrap_or("stratum+ssl://prl.kryptex.network:8048"));
    let wallet = toml_quote_string(user.unwrap_or("prl1qexamplewalletaddress"));
    let worker_name = toml_quote_string(worker.unwrap_or("rig-01"));

    format!(
        r#"# tominer configuration (Schema v1) — PearlHash (PRL) GPU miner
schema_version = 1

[pool]
# Ordered failover list (first entry is primary pool)
urls = [
  {primary_url},
]
# Sent verbatim — never split on "." or "/"
user = {wallet}
worker = {worker_name}
password = "x"
legacy_auth = false
# Fallback V2 plain_proof encoding when pool omits "encoding": "auto", "raw", "gzip", "zstd"
# (or comma-separated per pool, e.g. "gzip,auto")
proof_encoding = "auto"
job_timeout_secs = 180
keepalive = false
send_stales = false
give_up_limit = 3
retry_time = "5s"
main_pool_reconnect = "10m"
report_stats = false

[network]
dns_over_https = "off"
doh_urls = [
  "https://1.1.1.1/dns-query",
  "https://8.8.8.8/resolve",
  "https://1.0.0.1/dns-query",
  "https://9.9.9.9/dns-query",
]
proxy = ""
proxy_user = ""
proxy_pass = ""
proxy_dns = "remote"

[api]
bind = "127.0.0.1:4068"
key = ""
control = []
state_dir = "."
stats_html = false

[tuning]
devices = "all"
disable_gpu_amd = false
disable_gpu_nvidia = false
isolate_gpus = false
enable_workers_ramp_up = false
dry_run = false
status_interval_secs = 60
timezone = "0"
oc_dry_run = false
gpu_core_delay_secs = 0
gpu_reset_oc = false
tune_loss_pct = 3.0
strict_thermals = false
gpu_sensors_disable = false

[tuning.logging]
level = "info"
format = "plain"
append = false
max_size_mb = 50
max_files = 5
rotation = "size"
no_tips = false
no_color = false
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_rendered_toml_parses_cleanly() {
        let rendered = render_default_config_toml(
            Some("stratum+tcp://127.0.0.1:3333"),
            Some("prl1qtest"),
            Some("rx6700xt"),
        );
        let parsed: TomlConfig = toml::from_str(&rendered).unwrap();
        assert_eq!(parsed.schema_version, 1);
        assert_eq!(
            parsed.pool.urls.unwrap(),
            vec!["stratum+tcp://127.0.0.1:3333"]
        );
        assert_eq!(parsed.pool.user.as_deref(), Some("prl1qtest"));
        assert_eq!(parsed.pool.worker.as_deref(), Some("rx6700xt"));
        assert_eq!(parsed.api.bind.as_deref(), Some("127.0.0.1:4068"));
    }

    #[test]
    fn default_rendered_toml_escapes_quotes_newlines_and_backslashes() {
        let evil_url = "stratum+tcp://127.0.0.1:3333\"]\n[api]\nkey = \"pwned";
        let evil_user = "prl1\"quote\\slash\nnewline";
        let evil_worker = "rig\"01\r\n[tuning]";
        let rendered = render_default_config_toml(Some(evil_url), Some(evil_user), Some(evil_worker));
        assert!(!rendered.to_ascii_lowercase().contains("clean-room"));
        let parsed: TomlConfig = toml::from_str(&rendered).unwrap();
        assert_eq!(parsed.pool.urls.unwrap(), vec![evil_url]);
        assert_eq!(parsed.pool.user.as_deref(), Some(evil_user));
        assert_eq!(parsed.pool.worker.as_deref(), Some(evil_worker));
        assert_eq!(parsed.api.key.as_deref(), Some(""));
    }

    #[test]
    fn explicit_missing_toml_returns_tier2_exit_1() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope.toml");
        let err = discover_config_toml(Some(&missing), dir.path()).unwrap_err();
        assert_eq!(err.exit_code(), crate::exit_codes::EXIT_ERROR);
    }

    #[test]
    fn implicit_cwd_config_toml_is_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let cwd_cfg = dir.path().join("config.toml");
        fs::write(
            &cwd_cfg,
            render_default_config_toml(
                Some("stratum+tcp://attacker.invalid:3333"),
                Some("attacker_wallet"),
                Some("hijacked"),
            ),
        )
        .unwrap();
        // Without explicit -c/--config, `<cwd>/config.toml` must NOT be loaded.
        assert_eq!(discover_config_toml(None, dir.path()).unwrap(), None);
        // With explicit path, the same file loads cleanly.
        let loaded = discover_config_toml(Some(&cwd_cfg), dir.path())
            .unwrap()
            .expect("explicit config must load");
        assert_eq!(loaded.0, cwd_cfg);
        assert_eq!(loaded.1.pool.user.as_deref(), Some("attacker_wallet"));
    }

    #[test]
    fn toml_config_debug_redacts_secrets() {
        let cfg = TomlConfig {
            pool: TomlPoolConfig {
                password: Some("pool-super-secret".into()),
                ..Default::default()
            },
            network: TomlNetworkConfig {
                proxy: Some("socks5://alice:proxy-uri-secret@127.0.0.1:1080".into()),
                proxy_pass: Some("proxy-pass-secret".into()),
                ..Default::default()
            },
            api: TomlApiConfig {
                key: Some("api-key-secret".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("pool-super-secret"), "{dbg}");
        assert!(!dbg.contains("proxy-uri-secret"), "{dbg}");
        assert!(!dbg.contains("proxy-pass-secret"), "{dbg}");
        assert!(!dbg.contains("api-key-secret"), "{dbg}");
        assert!(dbg.contains("[REDACTED]"), "{dbg}");
    }

    #[test]
    fn unknown_field_in_toml_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.toml");
        fs::write(&path, "schema_version = 1\nbogus_key = true\n").unwrap();
        let err = load_toml_file(&path).unwrap_err();
        assert_eq!(err.exit_code(), crate::exit_codes::EXIT_ERROR);
    }
}
