//! Pearl Stratum `v2` / legacy V1 wire types, URI & identity rules, and target math.

use std::fmt;
use std::net::IpAddr;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_big_array::BigArray;
use thiserror::Error;

use crate::types::PciBusId;

/// Allowed Pearl Stratum transport schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolScheme {
    StratumTcp,
    StratumSsl,
    StratumTls,
    StratumSslInsecure,
}

impl PoolScheme {
    /// Canonical lowercase scheme string (without `://`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StratumTcp => "stratum+tcp",
            Self::StratumSsl => "stratum+ssl",
            Self::StratumTls => "stratum+tls",
            Self::StratumSslInsecure => "stratum+ssl-insecure",
        }
    }

    /// Returns `true` if the scheme wraps TCP in TLS (`rustls`).
    pub const fn uses_tls(self) -> bool {
        !matches!(self, Self::StratumTcp)
    }

    /// Returns `true` if TLS certificate verification is enforced.
    pub const fn verify_tls(self) -> bool {
        matches!(self, Self::StratumSsl | Self::StratumTls)
    }
}

impl fmt::Display for PoolScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Errors returned by Pearl protocol, URI, identity, or proof validation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProtocolError {
    #[error("invalid pool URI '{input}': missing '://' scheme separator")]
    MissingScheme { input: String },

    #[error("unsupported pool URI scheme '{scheme}': tominer supports stratum+tcp://, stratum+ssl://, stratum+tls://, stratum+ssl-insecure://")]
    UnsupportedScheme { scheme: String },

    #[error("invalid pool URI '{input}': {reason}")]
    InvalidUri { input: String, reason: &'static str },

    #[error("invalid pool port in '{input}': expected integer in 1..=65535")]
    InvalidPort { input: String },

    #[error("pool user/wallet must not be empty")]
    EmptyUser,

    #[error("pool worker '{worker}' must not contain ASCII whitespace")]
    InvalidWorkerWhitespace { worker: String },

    #[error("invalid Pearl mining params: {reason}")]
    InvalidMiningParams { reason: String },

    #[error("invalid proof encoding '{input}': expected 'raw', 'zstd', or 'gzip'")]
    InvalidProofEncoding { input: String },

    #[error(
        "invalid proof encoding preference '{input}': expected 'auto', 'raw', 'gzip', or 'zstd'"
    )]
    InvalidProofEncodingPreference { input: String },

    #[error("invalid PlainProof structure: {reason}")]
    InvalidProofStructure { reason: String },

    #[error("invalid hex for {field}: {detail}")]
    InvalidHex { field: &'static str, detail: String },

    #[error("invalid byte length for {field}: got {actual}, expected {expected}")]
    InvalidLength {
        field: &'static str,
        actual: usize,
        expected: usize,
    },

    #[error("invalid challenge difficulty {difficulty}: must be <= 64")]
    InvalidChallengeDifficulty { difficulty: u64 },

    #[error("invalid compact nbits 0x{nbits:08x}: {reason}")]
    InvalidNbits { nbits: u32, reason: &'static str },

    #[error("invalid difficulty {difficulty}: must be finite and > 0")]
    InvalidDifficulty { difficulty: String },

    #[error("unsupported Pearl cert_version {cert_version}: maximum supported version is {max_supported} (consensus guard)")]
    UnsupportedCertVersion {
        cert_version: u32,
        max_supported: u32,
    },
}

/// Maximum Pearl consensus `cert_version` supported by this build.
///
/// Unknown future versions (`> 3`) must be rejected cleanly so stale miners do not burn power on
/// incompatible hard-fork rules.
pub const MAX_SUPPORTED_CERT_VERSION: u32 = 3;

/// Minimum Pearl NoisyGEMM noise rank required by consensus.
pub const MIN_PEARL_RANK: u32 = 128;

/// Parsed and validated Pearl Stratum pool endpoint URI.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PoolUri {
    pub scheme: PoolScheme,
    pub host: String,
    pub port: u16,
}

impl PoolUri {
    /// Parses a Stratum pool URI (`stratum+tcp://`, `stratum+ssl://`, `stratum+tls://`,
    /// or `stratum+ssl-insecure://`), rejecting proprietary/unsupported schemes upfront.
    pub fn parse(input: &str) -> Result<Self, ProtocolError> {
        let trimmed = input.trim();
        let Some((raw_scheme, authority)) = trimmed.split_once("://") else {
            return Err(ProtocolError::MissingScheme {
                input: input.to_string(),
            });
        };

        let scheme_lc = raw_scheme.to_ascii_lowercase();
        let scheme = match scheme_lc.as_str() {
            "stratum+tcp" => PoolScheme::StratumTcp,
            "stratum+ssl" => PoolScheme::StratumSsl,
            "stratum+tls" => PoolScheme::StratumTls,
            "stratum+ssl-insecure" => PoolScheme::StratumSslInsecure,
            _ => {
                return Err(ProtocolError::UnsupportedScheme {
                    scheme: raw_scheme.to_string(),
                });
            }
        };

        if authority.is_empty() {
            return Err(ProtocolError::InvalidUri {
                input: input.to_string(),
                reason: "empty host:port",
            });
        }
        if authority.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control()) {
            return Err(ProtocolError::InvalidUri {
                input: input.to_string(),
                reason: "authority contains whitespace or control characters",
            });
        }
        if authority.contains('/') || authority.contains('?') || authority.contains('#') {
            return Err(ProtocolError::InvalidUri {
                input: input.to_string(),
                reason: "path, query, or fragment is not permitted in Stratum URI",
            });
        }
        if authority.contains('@') {
            return Err(ProtocolError::InvalidUri {
                input: input.to_string(),
                reason: "embedded credentials are not permitted in Stratum URI",
            });
        }

        let (host, port_str) = if let Some(rest) = authority.strip_prefix('[') {
            let Some((v6_host, after_bracket)) = rest.split_once(']') else {
                return Err(ProtocolError::InvalidUri {
                    input: input.to_string(),
                    reason: "unclosed IPv6 bracket",
                });
            };
            let Some(port_s) = after_bracket.strip_prefix(':') else {
                return Err(ProtocolError::InvalidPort {
                    input: input.to_string(),
                });
            };
            if v6_host.parse::<std::net::Ipv6Addr>().is_err() {
                return Err(ProtocolError::InvalidUri {
                    input: input.to_string(),
                    reason: "invalid IPv6 literal",
                });
            }
            (v6_host.to_ascii_lowercase(), port_s)
        } else {
            let Some((h, port_s)) = authority.rsplit_once(':') else {
                return Err(ProtocolError::InvalidPort {
                    input: input.to_string(),
                });
            };
            if h.contains(':') {
                return Err(ProtocolError::InvalidUri {
                    input: input.to_string(),
                    reason: "IPv6 literals must be enclosed in brackets",
                });
            }
            if !is_valid_host(h) {
                return Err(ProtocolError::InvalidUri {
                    input: input.to_string(),
                    reason: "invalid hostname or IPv4 literal",
                });
            }
            (h.to_ascii_lowercase(), port_s)
        };

        let port: u16 = port_str.parse().map_err(|_| ProtocolError::InvalidPort {
            input: input.to_string(),
        })?;
        if port == 0 {
            return Err(ProtocolError::InvalidPort {
                input: input.to_string(),
            });
        }

        Ok(Self { scheme, host, port })
    }

    /// Formats the canonical display URI (with brackets around IPv6 literals).
    pub fn display_url(&self) -> String {
        if self.host.contains(':') {
            format!("{}://[{}]:{}", self.scheme, self.host, self.port)
        } else {
            format!("{}://{}:{}", self.scheme, self.host, self.port)
        }
    }

    /// Returns `true` if the host is a numeric IPv4 or IPv6 literal.
    pub fn is_ip_literal(&self) -> bool {
        self.host.parse::<IpAddr>().is_ok()
    }

    /// Returns `true` if the host is a non-IP single-label or local-only DNS name
    /// (lacking `.`, or ending in `.local`, `.internal`, `.lan`, `.localhost`, or `localhost`).
    pub fn is_single_label_or_local(&self) -> bool {
        if self.is_ip_literal() {
            return false;
        }
        is_single_label_or_local_host(&self.host)
    }
}

/// Checks whether a hostname string (non-IP) is single-label or local-only.
pub fn is_single_label_or_local_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if h.parse::<IpAddr>().is_ok() {
        return false;
    }
    !h.contains('.')
        || h == "localhost"
        || h.ends_with(".localhost")
        || h.ends_with(".local")
        || h.ends_with(".internal")
        || h.ends_with(".lan")
}

fn is_valid_host(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 {
        return false;
    }
    if host.parse::<std::net::Ipv4Addr>().is_ok() {
        return true;
    }
    if host.starts_with('.') || host.ends_with('.') {
        return false;
    }
    for label in host.split('.') {
        if label.is_empty() || label.len() > 63 {
            return false;
        }
        if label.starts_with('-') || label.ends_with('-') {
            return false;
        }
        if !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return false;
        }
    }
    true
}

impl fmt::Display for PoolUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.display_url())
    }
}

impl FromStr for PoolUri {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl Serialize for PoolUri {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.display_url())
    }
}

impl<'de> Deserialize<'de> for PoolUri {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// Resolved pool login identity preserving verbatim `-u` and `-w` rules (Cases A/B/C).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolIdentity {
    /// Raw verbatim user/wallet string as supplied by the operator (never split).
    pub raw_user: String,
    /// Raw explicit worker string if provided and non-empty.
    pub raw_worker: Option<String>,
    /// Effective wallet string transmitted on the wire (`mining.authorize`).
    pub effective_wallet: String,
    /// Worker string transmitted in `mining.authorize` (`""` if unset).
    pub wire_worker: String,
}

impl PoolIdentity {
    /// Resolves `user` and optional `worker` per Cases A, B, and C:
    /// - Never splits `user`.
    /// - Rejects empty `user` or any ASCII whitespace in `worker`.
    /// - Case A (`user` contains `.` or `/`): `effective_wallet = user`, `wire_worker = worker.unwrap_or("")`.
    /// - Case B (`user` lacks `.` and `/`, non-empty `worker`): `effective_wallet = "{user}.{worker}"`, `wire_worker = worker`.
    /// - Case C (`user` lacks `.` and `/`, empty/unset `worker`): `effective_wallet = user`, `wire_worker = ""`.
    pub fn resolve(user: &str, worker: Option<&str>) -> Result<Self, ProtocolError> {
        if user.is_empty() {
            return Err(ProtocolError::EmptyUser);
        }

        if let Some(w) = worker {
            if w.bytes().any(|b| b.is_ascii_whitespace()) {
                return Err(ProtocolError::InvalidWorkerWhitespace {
                    worker: w.to_string(),
                });
            }
        }

        let explicit_worker = worker.filter(|w| !w.is_empty());
        let has_separator = user.contains('.') || user.contains('/');

        let (effective_wallet, wire_worker) = if has_separator {
            (
                user.to_string(),
                explicit_worker.unwrap_or_default().to_string(),
            )
        } else if let Some(w) = explicit_worker {
            (format!("{user}.{w}"), w.to_string())
        } else {
            (user.to_string(), String::new())
        };

        Ok(Self {
            raw_user: user.to_string(),
            raw_worker: explicit_worker.map(ToString::to_string),
            effective_wallet,
            wire_worker,
        })
    }
}

/// PearlHash / NoisyGEMM matrix geometry pushed by `pearl.set_mining_params`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PearlMiningParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u32,
    pub rows_pattern: u32,
    pub cols_pattern: u32,
}

impl PearlMiningParams {
    /// Canonical default architecture geometry (`4097 x 32768 x 4096`, `rank=128`, `16x16`).
    pub const fn default_arch() -> Self {
        Self {
            m: 4_097,
            n: 32_768,
            k: 4_096,
            rank: 128,
            rows_pattern: 16,
            cols_pattern: 16,
        }
    }

    /// Canonical hardware-aligned strided `16x12` profile (`16385 x 65536 x 8192`, `rank=128`).
    pub const fn gen_16x12() -> Self {
        Self {
            m: 16_385,
            n: 65_536,
            k: 8_192,
            rank: MIN_PEARL_RANK,
            rows_pattern: 16,
            cols_pattern: 12,
        }
    }

    /// Returns `true` when this geometry matches the `16x12` tile family.
    pub const fn is_16x12(&self) -> bool {
        self.rows_pattern == 16 && self.cols_pattern == 12
    }

    /// Converts these scalar parameters into a [`PearlMiningConfig`] defaulting to contiguous
    /// patterns (use [`PearlMiningConfig::with_strided_16x12`] for explicit strided `16x12`).
    pub fn into_mining_config(self) -> PearlMiningConfig {
        PearlMiningConfig::from_params(self)
    }

    /// Number of searchable rows `0..search_m()`, keeping row `m - 1` strictly disjoint
    /// as the per-nonce header/nonce row.
    pub const fn search_m(&self) -> u32 {
        if self.rows_pattern == 0 {
            return 0;
        }
        ((self.m.saturating_sub(1)) / self.rows_pattern) * self.rows_pattern
    }

    /// Validates strict Pearl consensus NoisyGEMM geometry invariants.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.m < 129
            || self.m > (1 << 24)
            || (self.m % 128 != 0 && (self.m - 1) % 128 != 0)
        {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!(
                    "m={} must be in 129..={} with m % 128 == 0 or (m - 1) % 128 == 0",
                    self.m,
                    1u32 << 24
                ),
            });
        }
        if self.n < 256 || self.n > (1 << 24) || self.n % 256 != 0 {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!(
                    "n={} must be in 256..={} and divisible by 256",
                    self.n,
                    1u32 << 24
                ),
            });
        }
        if self.k < 2048 || self.k > 65_536 || self.k % 128 != 0 {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!("k={} must be in 2048..=65536 and divisible by 128", self.k),
            });
        }
        if self.rank < MIN_PEARL_RANK {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!(
                    "rank={} violates consensus minimum rank >= {}",
                    self.rank, MIN_PEARL_RANK
                ),
            });
        }
        if self.rank != MIN_PEARL_RANK {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!(
                    "rank={} is unsupported (must be {})",
                    self.rank, MIN_PEARL_RANK
                ),
            });
        }
        if self.rows_pattern == 0
            || (self.rows_pattern > 1 && self.rows_pattern % 2 != 0)
            || self.cols_pattern == 0
            || (self.cols_pattern > 1 && self.cols_pattern % 2 != 0)
        {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!(
                    "tile dimensions ({}, {}) must be 1 or positive even integers",
                    self.rows_pattern, self.cols_pattern
                ),
            });
        }
        let tile_cells = self.rows_pattern.saturating_mul(self.cols_pattern);
        if !(32..=256).contains(&tile_cells) {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!(
                    "tile cells rows_pattern*cols_pattern={} must be in 32..=256",
                    tile_cells
                ),
            });
        }
        if self.search_m() < self.rows_pattern {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!(
                    "search_m={} must be >= rows_pattern={}",
                    self.search_m(),
                    self.rows_pattern
                ),
            });
        }
        let strip_bytes = (self.rows_pattern as u64)
            .saturating_add(self.cols_pattern as u64)
            .saturating_mul(self.k as u64);
        if strip_bytes > (1 << 22) {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!(
                    "worker strip size (h+w)*k={} exceeds 4 MiB limit",
                    strip_bytes
                ),
            });
        }
        Ok(())
    }
}

impl Default for PearlMiningParams {
    fn default() -> Self {
        Self::default_arch()
    }
}

/// Wire-serializable periodic pattern descriptor matching `pearl-pow-ref`'s `(stride, count)`
/// multi-level tile layout.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PeriodicPatternSpec {
    pub strides: Vec<(u32, u32)>,
}

impl PeriodicPatternSpec {
    /// Builds a contiguous pattern `[0, 1, ..., count - 1]` from a scalar dimension.
    pub fn contiguous(count: u32) -> Self {
        Self {
            strides: vec![(1, count)],
        }
    }

    /// Canonical hardware-aligned strided 16-row pattern: `[(1, 2), (8, 2), (32, 4)]`
    /// -> `[0, 1, 8, 9, 32, 33, 40, 41, 64, 65, 72, 73, 96, 97, 104, 105]`.
    pub fn strided_16_rows() -> Self {
        Self {
            strides: vec![(1, 2), (8, 2), (32, 4)],
        }
    }

    /// Canonical hardware-aligned strided 12-col pattern: `[(1, 2), (64, 6), (384, 1)]`
    /// -> `[0, 1, 64, 65, 128, 129, 192, 193, 256, 257, 320, 321]`.
    pub fn strided_12_cols() -> Self {
        Self {
            strides: vec![(1, 2), (64, 6), (384, 1)],
        }
    }

    /// Canonical Turing (`sm_75`) `128x256` compact128 strided 8-col pattern:
    /// `[(1, 2), (64, 4), (256, 1)]` -> `[0, 1, 64, 65, 128, 129, 192, 193]`.
    pub fn strided_turing_8_cols() -> Self {
        Self {
            strides: vec![(1, 2), (64, 4), (256, 1)],
        }
    }

    /// Canonical RDNA2 (`gfx103x`) strided 8-row pattern: `[(1, 4), (64, 2)]` (period `128`,
    /// indices `[0, 1, 2, 3, 64, 65, 66, 67]`, valid offsets `0, 4, ..., 60` mod 128).
    pub fn strided_rdna2_8_rows() -> Self {
        Self {
            strides: vec![(1, 4), (64, 2)],
        }
    }

    /// Canonical RDNA2 (`gfx103x`) strided 16-col pattern: `[(1, 4), (64, 4)]` (period `256`,
    /// indices `[0..=3, 64..=67, 128..=131, 192..=195]`, valid offsets `0, 4, ..., 60` mod 256).
    pub fn strided_rdna2_16_cols() -> Self {
        Self {
            strides: vec![(1, 4), (64, 4)],
        }
    }

    /// Canonical RDNA3/4 (`gfx11xx`/`gfx12xx`) WMMA strided 8-row pattern: `[(16, 8)]`
    /// (period `128`, indices `[0, 16, 32, 48, 64, 80, 96, 112]`, valid offsets `0..=15` mod 128).
    pub fn strided_rdna34_8_rows() -> Self {
        Self {
            strides: vec![(16, 8)],
        }
    }

    /// Canonical RDNA3 (`gfx11xx`) Wave32 WMMA strided 16-col pattern: `[(2, 16)]`
    /// (period `32`, indices `[0, 2, 4, ..., 30]`, valid offsets `0, 1` mod 32).
    pub fn strided_rdna3_16_cols() -> Self {
        Self {
            strides: vec![(2, 16)],
        }
    }

    /// Canonical RDNA4 (`gfx12xx`) Wave64 WMMA strided 16-col pattern: `[(1, 4), (16, 4)]`
    /// (period `64`, indices `[0..=3, 16..=19, 32..=35, 48..=51]`, valid offsets `0, 4, 8, 12` mod 64).
    pub fn strided_rdna4_16_cols() -> Self {
        Self {
            strides: vec![(1, 4), (16, 4)],
        }
    }

    /// Number of indices emitted by this pattern (`0` if empty or overflowing).
    pub fn len(&self) -> usize {
        if self.strides.is_empty() {
            return 0;
        }
        self.strides
            .iter()
            .try_fold(1usize, |acc, &(_, count)| acc.checked_mul(count as usize))
            .unwrap_or(0)
    }

    /// Returns `true` if the pattern emits zero indices.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Expands the base indices for offset `0`.
    pub fn indices(&self) -> Vec<u32> {
        let mut out = vec![0u32];
        for &(stride, count) in &self.strides {
            if count == 0 {
                return Vec::new();
            }
            let prev_len = out.len();
            let mut next = Vec::with_capacity(prev_len.saturating_mul(count as usize));
            for j in 0..count {
                let delta = j.saturating_mul(stride);
                for &base in &out {
                    next.push(base.saturating_add(delta));
                }
            }
            out = next;
        }
        out
    }

    /// Validates that every `(stride, count)` step is non-zero and all generated indices are
    /// strictly ascending and unique.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.strides.is_empty() {
            return Err(ProtocolError::InvalidMiningParams {
                reason: "periodic pattern strides must not be empty".into(),
            });
        }
        for &(stride, count) in &self.strides {
            if stride == 0 || count == 0 {
                return Err(ProtocolError::InvalidMiningParams {
                    reason: format!(
                        "periodic pattern step ({stride}, {count}) must have non-zero stride and count"
                    ),
                });
            }
        }
        let idxs = self.indices();
        if idxs.is_empty() {
            return Err(ProtocolError::InvalidMiningParams {
                reason: "periodic pattern produced zero indices".into(),
            });
        }
        for win in idxs.windows(2) {
            if win[1] <= win[0] {
                return Err(ProtocolError::InvalidMiningParams {
                    reason: format!(
                        "periodic pattern indices must be strictly ascending: {:?} before {:?}",
                        win[0], win[1]
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Extended Pearl mining configuration carrying scalar consensus [`PearlMiningParams`] plus
/// optional explicit strided [`PeriodicPatternSpec`] overrides.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PearlMiningConfig {
    #[serde(flatten)]
    pub params: PearlMiningParams,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows_pattern_spec: Option<PeriodicPatternSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cols_pattern_spec: Option<PeriodicPatternSpec>,
}

impl PearlMiningConfig {
    /// Creates a [`PearlMiningConfig`] from scalar parameters, defaulting to contiguous
    /// patterns when no explicit `rows_pattern_spec` / `cols_pattern_spec` is provided.
    pub fn from_params(params: PearlMiningParams) -> Self {
        Self {
            params,
            rows_pattern_spec: None,
            cols_pattern_spec: None,
        }
    }

    /// Creates a [`PearlMiningConfig`] with canonical strided `16x12` periodic pattern specs.
    pub fn with_strided_16x12(params: PearlMiningParams) -> Self {
        Self {
            params,
            rows_pattern_spec: Some(PeriodicPatternSpec::strided_16_rows()),
            cols_pattern_spec: Some(PeriodicPatternSpec::strided_12_cols()),
        }
    }

    /// Returns `true` if this config uses the canonical `sm_80+` strided `16x12` pattern pair.
    pub fn is_strided_16x12(&self) -> bool {
        self.params.rows_pattern == 16
            && self.params.cols_pattern == 12
            && self.rows_pattern_spec.as_ref() == Some(&PeriodicPatternSpec::strided_16_rows())
            && self.cols_pattern_spec.as_ref() == Some(&PeriodicPatternSpec::strided_12_cols())
    }

    /// Creates a [`PearlMiningConfig`] with canonical Turing (`sm_75`) strided `16x8` pattern specs.
    pub fn with_strided_turing_16x8(params: PearlMiningParams) -> Self {
        Self {
            params,
            rows_pattern_spec: Some(PeriodicPatternSpec::strided_16_rows()),
            cols_pattern_spec: Some(PeriodicPatternSpec::strided_turing_8_cols()),
        }
    }

    /// Returns `true` if this config uses the canonical Turing (`sm_75`) strided `16x8` pattern pair.
    pub fn is_strided_turing_16x8(&self) -> bool {
        self.params.rows_pattern == 16
            && self.params.cols_pattern == 8
            && self.rows_pattern_spec.as_ref() == Some(&PeriodicPatternSpec::strided_16_rows())
            && self.cols_pattern_spec.as_ref() == Some(&PeriodicPatternSpec::strided_turing_8_cols())
    }

    /// Canonical strided `16x12` config (`16385 x 65536 x 8192`, `rank=128`).
    pub fn gen_16x12() -> Self {
        Self::with_strided_16x12(PearlMiningParams::gen_16x12())
    }

    /// Creates a [`PearlMiningConfig`] with canonical RDNA2 (`gfx103x`) strided `8x16` patterns.
    pub fn with_strided_rdna2_8x16(params: PearlMiningParams) -> Self {
        Self {
            params,
            rows_pattern_spec: Some(PeriodicPatternSpec::strided_rdna2_8_rows()),
            cols_pattern_spec: Some(PeriodicPatternSpec::strided_rdna2_16_cols()),
        }
    }

    /// Creates a [`PearlMiningConfig`] with canonical RDNA3 (`gfx11xx`) Wave32 WMMA strided `8x16` patterns.
    pub fn with_strided_rdna3_8x16(params: PearlMiningParams) -> Self {
        Self {
            params,
            rows_pattern_spec: Some(PeriodicPatternSpec::strided_rdna34_8_rows()),
            cols_pattern_spec: Some(PeriodicPatternSpec::strided_rdna3_16_cols()),
        }
    }

    /// Creates a [`PearlMiningConfig`] with canonical RDNA4 (`gfx12xx`) Wave64 WMMA strided `8x16` patterns.
    pub fn with_strided_rdna4_8x16(params: PearlMiningParams) -> Self {
        Self {
            params,
            rows_pattern_spec: Some(PeriodicPatternSpec::strided_rdna34_8_rows()),
            cols_pattern_spec: Some(PeriodicPatternSpec::strided_rdna4_16_cols()),
        }
    }

    /// Returns `true` if this config uses the canonical RDNA2 strided `8x16` pattern pair.
    pub fn is_strided_rdna2_8x16(&self) -> bool {
        self.params.rows_pattern == 8
            && self.params.cols_pattern == 16
            && self.rows_pattern_spec.as_ref() == Some(&PeriodicPatternSpec::strided_rdna2_8_rows())
            && self.cols_pattern_spec.as_ref() == Some(&PeriodicPatternSpec::strided_rdna2_16_cols())
    }

    /// Returns `true` if this config uses the canonical RDNA3 WMMA strided `8x16` pattern pair.
    pub fn is_strided_rdna3_8x16(&self) -> bool {
        self.params.rows_pattern == 8
            && self.params.cols_pattern == 16
            && self.rows_pattern_spec.as_ref()
                == Some(&PeriodicPatternSpec::strided_rdna34_8_rows())
            && self.cols_pattern_spec.as_ref()
                == Some(&PeriodicPatternSpec::strided_rdna3_16_cols())
    }

    /// Returns `true` if this config uses the canonical RDNA4 WMMA strided `8x16` pattern pair.
    pub fn is_strided_rdna4_8x16(&self) -> bool {
        self.params.rows_pattern == 8
            && self.params.cols_pattern == 16
            && self.rows_pattern_spec.as_ref()
                == Some(&PeriodicPatternSpec::strided_rdna34_8_rows())
            && self.cols_pattern_spec.as_ref()
                == Some(&PeriodicPatternSpec::strided_rdna4_16_cols())
    }

    /// Creates a [`PearlMiningConfig`] with explicit pattern overrides.
    pub fn with_patterns(
        params: PearlMiningParams,
        rows_pattern_spec: Option<PeriodicPatternSpec>,
        cols_pattern_spec: Option<PeriodicPatternSpec>,
    ) -> Self {
        Self {
            params,
            rows_pattern_spec,
            cols_pattern_spec,
        }
    }

    /// Effective row pattern (explicit override if set, else contiguous `params.rows_pattern`).
    pub fn effective_rows_pattern(&self) -> PeriodicPatternSpec {
        self.rows_pattern_spec
            .clone()
            .unwrap_or_else(|| PeriodicPatternSpec::contiguous(self.params.rows_pattern))
    }

    /// Effective column pattern (explicit override if set, else contiguous `params.cols_pattern`).
    pub fn effective_cols_pattern(&self) -> PeriodicPatternSpec {
        self.cols_pattern_spec
            .clone()
            .unwrap_or_else(|| PeriodicPatternSpec::contiguous(self.params.cols_pattern))
    }

    /// Validates both scalar consensus params and any explicit periodic pattern specs.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        self.params.validate()?;
        if let Some(ref rows) = self.rows_pattern_spec {
            rows.validate()?;
            if rows.len() != self.params.rows_pattern as usize {
                return Err(ProtocolError::InvalidMiningParams {
                    reason: format!(
                        "rows_pattern_spec emits {} indices, expected rows_pattern={}",
                        rows.len(),
                        self.params.rows_pattern
                    ),
                });
            }
        }
        if let Some(ref cols) = self.cols_pattern_spec {
            cols.validate()?;
            if cols.len() != self.params.cols_pattern as usize {
                return Err(ProtocolError::InvalidMiningParams {
                    reason: format!(
                        "cols_pattern_spec emits {} indices, expected cols_pattern={}",
                        cols.len(),
                        self.params.cols_pattern
                    ),
                });
            }
        }
        Ok(())
    }
}

/// How noise seeds are derived from the A/B Merkle roots based on Pearl `cert_version`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SeedDerivation {
    /// Pre-V3 chain (`cert_version < 3`): raw Merkle roots feed into the seed chain.
    Legacy,
    /// V3 chain (`cert_version == 3`): Merkle roots are domain-salted with matrix dimensions.
    Salted,
}

impl SeedDerivation {
    /// Maps Pearl block/job `cert_version` to the active noise-seed derivation rule.
    pub const fn from_cert_version(cert_version: u32) -> Self {
        if cert_version >= 3 {
            Self::Salted
        } else {
            Self::Legacy
        }
    }

    /// Validates `cert_version <= MAX_SUPPORTED_CERT_VERSION` before mapping to a seed rule.
    pub fn try_from_cert_version(cert_version: u32) -> Result<Self, ProtocolError> {
        if cert_version > MAX_SUPPORTED_CERT_VERSION {
            return Err(ProtocolError::UnsupportedCertVersion {
                cert_version,
                max_supported: MAX_SUPPORTED_CERT_VERSION,
            });
        }
        Ok(Self::from_cert_version(cert_version))
    }
}

/// Negotiated compression codec for `mining.submit` `"plain_proof"` payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProofEncoding {
    #[default]
    Raw,
    Zstd,
    Gzip,
}

impl fmt::Display for ProofEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Raw => f.write_str("raw"),
            Self::Zstd => f.write_str("zstd"),
            Self::Gzip => f.write_str("gzip"),
        }
    }
}

impl FromStr for ProofEncoding {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "raw" | "none" | "plain" => Ok(Self::Raw),
            "zstd" => Ok(Self::Zstd),
            "gzip" => Ok(Self::Gzip),
            _ => Err(ProtocolError::InvalidProofEncoding {
                input: s.to_string(),
            }),
        }
    }
}

/// Operator fallback preference for Pearl Stratum `v2` `"plain_proof"` encoding when a pool's
/// `mining.authorize` response omits an explicit `"encoding"` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProofEncodingPreference {
    /// Default: start with raw uncompressed proofs when the pool omits `"encoding"`, and
    /// automatically switch to `gzip`/`zstd` if the pool rejects a share citing a compression
    /// mismatch (e.g. HeroMiners' `plain_proof gunzip failed: Z_DATA_ERROR`).
    #[default]
    Auto,
    Raw,
    Zstd,
    Gzip,
}

impl ProofEncodingPreference {
    /// Returns the explicit [`ProofEncoding`] if this preference is not [`Self::Auto`].
    pub const fn explicit_encoding(self) -> Option<ProofEncoding> {
        match self {
            Self::Auto => None,
            Self::Raw => Some(ProofEncoding::Raw),
            Self::Zstd => Some(ProofEncoding::Zstd),
            Self::Gzip => Some(ProofEncoding::Gzip),
        }
    }
}

impl fmt::Display for ProofEncodingPreference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Raw => f.write_str("raw"),
            Self::Zstd => f.write_str("zstd"),
            Self::Gzip => f.write_str("gzip"),
        }
    }
}

impl FromStr for ProofEncodingPreference {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "raw" | "none" | "plain" => Ok(Self::Raw),
            "zstd" => Ok(Self::Zstd),
            "gzip" => Ok(Self::Gzip),
            _ => Err(ProtocolError::InvalidProofEncodingPreference {
                input: s.to_string(),
            }),
        }
    }
}

/// Bincode 1.3 serde adapter matching `pearl-blake3`'s `Vec<&[u8]>` / `Vec<Vec<u8>>` wire encoding
/// for `[u8; 1024]` leaf chunks (emits an 8-byte LE `1024u64` length prefix per leaf).
mod serde_chunk_vec {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub const MERKLE_CHUNK_LEN: usize = 1024;

    pub fn serialize<S: Serializer>(
        data: &[[u8; MERKLE_CHUNK_LEN]],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let vecs: Vec<&[u8]> = data.iter().map(|a| a.as_slice()).collect();
        vecs.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<[u8; MERKLE_CHUNK_LEN]>, D::Error> {
        let vecs: Vec<Vec<u8>> = Vec::deserialize(deserializer)?;
        vecs.into_iter()
            .map(|v| {
                v.try_into()
                    .map_err(|_| serde::de::Error::custom("leaf data must be 1024 bytes"))
            })
            .collect()
    }
}

/// Multi-leaf BLAKE3 Merkle inclusion proof matching `pearl_blake3::MerkleProof`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProof {
    #[serde(with = "serde_chunk_vec")]
    pub leaf_data: Vec<[u8; 1024]>,
    pub leaf_indices: Vec<usize>,
    pub total_leaves: usize,
    pub root: [u8; 32],
    pub siblings: Vec<[u8; 32]>,
}

/// Paired Merkle proof + opened row/column indices for a single matrix (`a` or `bt`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatrixMerkleProof {
    pub proof: MerkleProof,
    pub row_indices: Vec<usize>,
}

/// MoE-specific proof parameters matching `zk_pow::ffi::plain_proof::MoEProofParams`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoEProofParams {
    pub e: usize,
    pub top_k: usize,
    pub expert_idx: u16,
    pub routing_end_offsets: Vec<u32>,
    pub inner_a_rows: Vec<usize>,
    pub routing_proof: MerkleProof,
}

/// Canonical Pearl mainnet submission proof matching `zk_pow::ffi::plain_proof::PlainProof`,
/// serialized via `bincode -> zstd|gzip -> base64`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlainProof {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub noise_rank: usize,
    pub a: MatrixMerkleProof,
    pub bt: MatrixMerkleProof,
    pub moe: Option<MoEProofParams>,
}

impl PlainProof {
    /// Validates basic structural invariants on a dense `PlainProof` before wire encoding/decoding.
    pub fn validate_structure(&self) -> Result<(), ProtocolError> {
        if self.m == 0 || self.n == 0 {
            return Err(ProtocolError::InvalidProofStructure {
                reason: format!("m={} and n={} must be non-zero", self.m, self.n),
            });
        }
        if self.k < 1024 {
            return Err(ProtocolError::InvalidProofStructure {
                reason: format!("k={} must be >= 1024", self.k),
            });
        }
        if self.noise_rank < 128 {
            return Err(ProtocolError::InvalidProofStructure {
                reason: format!("noise_rank={} must be >= 128", self.noise_rank),
            });
        }
        if self.moe.is_some() {
            return Err(ProtocolError::InvalidProofStructure {
                reason: "MoE proofs are unsupported on dense-only mainnet".to_string(),
            });
        }

        for (name, mat) in [("a", &self.a), ("bt", &self.bt)] {
            if mat.proof.leaf_indices.is_empty() {
                return Err(ProtocolError::InvalidProofStructure {
                    reason: format!("{name}.proof.leaf_indices must be non-empty"),
                });
            }
            if mat.proof.leaf_data.len() != mat.proof.leaf_indices.len() {
                return Err(ProtocolError::InvalidProofStructure {
                    reason: format!(
                        "{name}.proof.leaf_data len ({}) != leaf_indices len ({})",
                        mat.proof.leaf_data.len(),
                        mat.proof.leaf_indices.len()
                    ),
                });
            }
            if !mat.proof.leaf_indices.windows(2).all(|w| w[0] < w[1]) {
                return Err(ProtocolError::InvalidProofStructure {
                    reason: format!("{name}.proof.leaf_indices must be strictly sorted and unique"),
                });
            }
            if mat
                .proof
                .leaf_indices
                .last()
                .is_some_and(|&idx| idx >= mat.proof.total_leaves)
            {
                return Err(ProtocolError::InvalidProofStructure {
                    reason: format!("{name}.proof.leaf_indices contains out-of-range index"),
                });
            }
            if mat.row_indices.is_empty() {
                return Err(ProtocolError::InvalidProofStructure {
                    reason: format!("{name}.row_indices must be non-empty"),
                });
            }
            if !mat.row_indices.windows(2).all(|w| w[0] < w[1]) {
                return Err(ProtocolError::InvalidProofStructure {
                    reason: format!("{name}.row_indices must be strictly sorted and unique"),
                });
            }
        }

        Ok(())
    }
}

fn proof_err(reason: impl Into<String>) -> ProtocolError {
    ProtocolError::InvalidProofStructure {
        reason: reason.into(),
    }
}

fn merkle_proof_bincode_size(proof: &MerkleProof) -> Result<usize, ProtocolError> {
    const CHUNK_WIRE_BYTES: usize = 8 + serde_chunk_vec::MERKLE_CHUNK_LEN;
    let leaf_data_bytes = proof
        .leaf_data
        .len()
        .checked_mul(CHUNK_WIRE_BYTES)
        .ok_or_else(|| proof_err("MerkleProof.leaf_data size overflow"))?;
    let leaf_idx_bytes = proof
        .leaf_indices
        .len()
        .checked_mul(8)
        .ok_or_else(|| proof_err("MerkleProof.leaf_indices size overflow"))?;
    let siblings_bytes = proof
        .siblings
        .len()
        .checked_mul(32)
        .ok_or_else(|| proof_err("MerkleProof.siblings size overflow"))?;
    8usize
        .checked_add(leaf_data_bytes)
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(leaf_idx_bytes))
        .and_then(|n| n.checked_add(8)) // total_leaves
        .and_then(|n| n.checked_add(32)) // root (fixed [u8; 32], no len prefix)
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(siblings_bytes))
        .ok_or_else(|| proof_err("MerkleProof serialized size overflow"))
}

fn matrix_proof_bincode_size(mat: &MatrixMerkleProof) -> Result<usize, ProtocolError> {
    let mp = merkle_proof_bincode_size(&mat.proof)?;
    let rows = mat
        .row_indices
        .len()
        .checked_mul(8)
        .ok_or_else(|| proof_err("MatrixMerkleProof.row_indices size overflow"))?;
    mp.checked_add(8)
        .and_then(|n| n.checked_add(rows))
        .ok_or_else(|| proof_err("MatrixMerkleProof serialized size overflow"))
}

fn moe_proof_bincode_size(moe: &MoEProofParams) -> Result<usize, ProtocolError> {
    let offsets = moe
        .routing_end_offsets
        .len()
        .checked_mul(4)
        .ok_or_else(|| proof_err("MoEProofParams.routing_end_offsets size overflow"))?;
    let rows = moe
        .inner_a_rows
        .len()
        .checked_mul(8)
        .ok_or_else(|| proof_err("MoEProofParams.inner_a_rows size overflow"))?;
    let rp = merkle_proof_bincode_size(&moe.routing_proof)?;
    (8usize + 8 + 2 + 8)
        .checked_add(offsets)
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(rows))
        .and_then(|n| n.checked_add(rp))
        .ok_or_else(|| proof_err("MoEProofParams serialized size overflow"))
}

fn push_usize_le(out: &mut Vec<u8>, v: usize) -> Result<(), ProtocolError> {
    let v64 = u64::try_from(v).map_err(|_| proof_err("usize exceeds u64 wire range"))?;
    out.extend_from_slice(&v64.to_le_bytes());
    Ok(())
}

fn write_merkle_proof_bincode(out: &mut Vec<u8>, proof: &MerkleProof) -> Result<(), ProtocolError> {
    push_usize_le(out, proof.leaf_data.len())?;
    let chunk_len = serde_chunk_vec::MERKLE_CHUNK_LEN as u64;
    for chunk in &proof.leaf_data {
        out.extend_from_slice(&chunk_len.to_le_bytes());
        out.extend_from_slice(chunk);
    }
    push_usize_le(out, proof.leaf_indices.len())?;
    for &idx in &proof.leaf_indices {
        push_usize_le(out, idx)?;
    }
    push_usize_le(out, proof.total_leaves)?;
    out.extend_from_slice(&proof.root);
    push_usize_le(out, proof.siblings.len())?;
    for sib in &proof.siblings {
        out.extend_from_slice(sib);
    }
    Ok(())
}

fn write_matrix_proof_bincode(
    out: &mut Vec<u8>,
    mat: &MatrixMerkleProof,
) -> Result<(), ProtocolError> {
    write_merkle_proof_bincode(out, &mat.proof)?;
    push_usize_le(out, mat.row_indices.len())?;
    for &row in &mat.row_indices {
        push_usize_le(out, row)?;
    }
    Ok(())
}

/// Encodes a [`PlainProof`] using the exact `bincode` 1.3 little-endian fixed-int wire layout
/// expected by Pearl Stratum v2 (`8`-byte LE `u64` length prefixes, `8`-byte LE `1024` prefix
/// before each Merkle leaf chunk, raw fixed-size `[u8; 32]` hashes without length prefixes, and
/// `0x00`/`0x01` `Option` tag for `moe`).
pub fn encode_plain_proof_bincode(proof: &PlainProof) -> Result<Vec<u8>, ProtocolError> {
    let a_size = matrix_proof_bincode_size(&proof.a)?;
    let bt_size = matrix_proof_bincode_size(&proof.bt)?;
    let moe_size = match &proof.moe {
        None => 1usize,
        Some(moe) => 1usize
            .checked_add(moe_proof_bincode_size(moe)?)
            .ok_or_else(|| proof_err("PlainProof serialized size overflow"))?,
    };
    let total_size = 32usize
        .checked_add(a_size)
        .and_then(|n| n.checked_add(bt_size))
        .and_then(|n| n.checked_add(moe_size))
        .ok_or_else(|| proof_err("PlainProof serialized size overflow"))?;

    let mut out = Vec::with_capacity(total_size);
    push_usize_le(&mut out, proof.m)?;
    push_usize_le(&mut out, proof.n)?;
    push_usize_le(&mut out, proof.k)?;
    push_usize_le(&mut out, proof.noise_rank)?;
    write_matrix_proof_bincode(&mut out, &proof.a)?;
    write_matrix_proof_bincode(&mut out, &proof.bt)?;
    match &proof.moe {
        None => out.push(0x00),
        Some(moe) => {
            out.push(0x01);
            push_usize_le(&mut out, moe.e)?;
            push_usize_le(&mut out, moe.top_k)?;
            out.extend_from_slice(&moe.expert_idx.to_le_bytes());
            push_usize_le(&mut out, moe.routing_end_offsets.len())?;
            for &off in &moe.routing_end_offsets {
                out.extend_from_slice(&off.to_le_bytes());
            }
            push_usize_le(&mut out, moe.inner_a_rows.len())?;
            for &row in &moe.inner_a_rows {
                push_usize_le(&mut out, row)?;
            }
            write_merkle_proof_bincode(&mut out, &moe.routing_proof)?;
        }
    }
    debug_assert_eq!(out.len(), total_size);
    Ok(out)
}

struct BincodeCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BincodeCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_slice(&mut self, len: usize, label: &str) -> Result<&'a [u8], ProtocolError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| proof_err(format!("unexpected EOF reading {label}")))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| proof_err(format!("unexpected EOF reading {label}")))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self, label: &str) -> Result<[u8; N], ProtocolError> {
        let slice = self.read_slice(N, label)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(slice);
        Ok(arr)
    }

    fn read_u8(&mut self, label: &str) -> Result<u8, ProtocolError> {
        Ok(self.read_array::<1>(label)?[0])
    }

    fn read_u16_le(&mut self, label: &str) -> Result<u16, ProtocolError> {
        Ok(u16::from_le_bytes(self.read_array::<2>(label)?))
    }

    fn read_u32_le(&mut self, label: &str) -> Result<u32, ProtocolError> {
        Ok(u32::from_le_bytes(self.read_array::<4>(label)?))
    }

    fn read_u64_le(&mut self, label: &str) -> Result<u64, ProtocolError> {
        Ok(u64::from_le_bytes(self.read_array::<8>(label)?))
    }

    fn read_usize_le(&mut self, label: &str) -> Result<usize, ProtocolError> {
        let raw = self.read_u64_le(label)?;
        usize::try_from(raw)
            .map_err(|_| proof_err(format!("{label} value {raw} exceeds platform usize")))
    }

    /// Reads an 8-byte LE sequence length and verifies that `len * elem_min_bytes` fits inside
    /// the remaining unread input before any caller allocates via `Vec::with_capacity`.
    fn read_seq_len(&mut self, elem_min_bytes: usize, label: &str) -> Result<usize, ProtocolError> {
        let len = self.read_usize_le(label)?;
        let min_needed = len
            .checked_mul(elem_min_bytes)
            .ok_or_else(|| proof_err(format!("{label} length {len} overflows wire bounds")))?;
        if min_needed > self.remaining() {
            return Err(proof_err(format!(
                "{label} declares {len} elements (min {min_needed} B) exceeding {} remaining bytes",
                self.remaining()
            )));
        }
        Ok(len)
    }

    fn read_merkle_proof(&mut self, label: &str) -> Result<MerkleProof, ProtocolError> {
        const CHUNK_WIRE_BYTES: usize = 8 + serde_chunk_vec::MERKLE_CHUNK_LEN;
        let leaf_count = self.read_seq_len(CHUNK_WIRE_BYTES, label)?;
        let mut leaf_data = Vec::with_capacity(leaf_count);
        for _ in 0..leaf_count {
            let chunk_len = self.read_u64_le("leaf_data chunk length")?;
            if chunk_len != serde_chunk_vec::MERKLE_CHUNK_LEN as u64 {
                return Err(proof_err(format!(
                    "leaf data must be {} bytes (got {chunk_len})",
                    serde_chunk_vec::MERKLE_CHUNK_LEN
                )));
            }
            leaf_data.push(self.read_array::<{ serde_chunk_vec::MERKLE_CHUNK_LEN }>("leaf_data")?);
        }

        let idx_count = self.read_seq_len(8, "leaf_indices")?;
        let mut leaf_indices = Vec::with_capacity(idx_count);
        for _ in 0..idx_count {
            leaf_indices.push(self.read_usize_le("leaf_index")?);
        }

        let total_leaves = self.read_usize_le("total_leaves")?;
        let root = self.read_array::<32>("root")?;

        let sib_count = self.read_seq_len(32, "siblings")?;
        let mut siblings = Vec::with_capacity(sib_count);
        for _ in 0..sib_count {
            siblings.push(self.read_array::<32>("sibling")?);
        }

        Ok(MerkleProof {
            leaf_data,
            leaf_indices,
            total_leaves,
            root,
            siblings,
        })
    }

    fn read_matrix_proof(&mut self, label: &str) -> Result<MatrixMerkleProof, ProtocolError> {
        let proof = self.read_merkle_proof(label)?;
        let row_count = self.read_seq_len(8, "row_indices")?;
        let mut row_indices = Vec::with_capacity(row_count);
        for _ in 0..row_count {
            row_indices.push(self.read_usize_le("row_index")?);
        }
        Ok(MatrixMerkleProof { proof, row_indices })
    }
}

/// Strictly bounds-checked decoder for `bincode` 1.3 little-endian fixed-int encoded
/// [`PlainProof`] payloads.
///
/// Enforces `bytes.len() <= max_bytes`, validates every sequence element count against remaining
/// input bytes before any `Vec::with_capacity` allocation, checks exact 1024-byte leaf chunk
/// lengths, validates the `Option<MoEProofParams>` discriminant (`0x00`/`0x01`), and rejects any
/// trailing bytes.
pub fn decode_plain_proof_bincode(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<PlainProof, ProtocolError> {
    if bytes.len() > max_bytes {
        return Err(proof_err(format!(
            "PlainProof payload {} exceeds {} B limit",
            bytes.len(),
            max_bytes
        )));
    }
    let mut cur = BincodeCursor::new(bytes);
    let m = cur.read_usize_le("PlainProof.m")?;
    let n = cur.read_usize_le("PlainProof.n")?;
    let k = cur.read_usize_le("PlainProof.k")?;
    let noise_rank = cur.read_usize_le("PlainProof.noise_rank")?;
    let a = cur.read_matrix_proof("PlainProof.a")?;
    let bt = cur.read_matrix_proof("PlainProof.bt")?;
    let moe = match cur.read_u8("PlainProof.moe tag")? {
        0x00 => None,
        0x01 => {
            let e = cur.read_usize_le("MoEProofParams.e")?;
            let top_k = cur.read_usize_le("MoEProofParams.top_k")?;
            let expert_idx = cur.read_u16_le("MoEProofParams.expert_idx")?;
            let off_count = cur.read_seq_len(4, "MoEProofParams.routing_end_offsets")?;
            let mut routing_end_offsets = Vec::with_capacity(off_count);
            for _ in 0..off_count {
                routing_end_offsets.push(cur.read_u32_le("routing_end_offset")?);
            }
            let row_count = cur.read_seq_len(8, "MoEProofParams.inner_a_rows")?;
            let mut inner_a_rows = Vec::with_capacity(row_count);
            for _ in 0..row_count {
                inner_a_rows.push(cur.read_usize_le("inner_a_row")?);
            }
            let routing_proof = cur.read_merkle_proof("MoEProofParams.routing_proof")?;
            Some(MoEProofParams {
                e,
                top_k,
                expert_idx,
                routing_end_offsets,
                inner_a_rows,
                routing_proof,
            })
        }
        tag => {
            return Err(proof_err(format!(
                "invalid PlainProof.moe Option discriminant 0x{tag:02x} (expected 0x00 or 0x01)"
            )));
        }
    };
    if cur.remaining() != 0 {
        return Err(proof_err(format!(
            "unexpected {} trailing bytes in PlainProof payload",
            cur.remaining()
        )));
    }
    Ok(PlainProof {
        m,
        n,
        k,
        noise_rank,
        a,
        bt,
        moe,
    })
}

fn default_cert_version() -> u32 {
    3
}

/// Active validated Pearl mining job distributed via `watch` or IPC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveJob {
    pub job_generation: u64,
    pub job_id: String,
    #[serde(with = "BigArray")]
    pub header_76b: [u8; 76],
    pub target_be: [u8; 32],
    pub clean_jobs: bool,
    #[serde(default = "default_cert_version")]
    pub cert_version: u32,
    #[serde(default)]
    pub height: Option<u64>,
    #[serde(default)]
    pub diff: Option<f64>,
    pub params: PearlMiningParams,
}

impl ActiveJob {
    /// Decodes a strict 76-byte (152 hex chars) Pearl block header.
    pub fn decode_header_hex(hex_str: &str) -> Result<[u8; 76], ProtocolError> {
        let bytes = hex::decode(hex_str.trim()).map_err(|e| ProtocolError::InvalidHex {
            field: "header",
            detail: e.to_string(),
        })?;
        let actual = bytes.len();
        bytes.try_into().map_err(|_| ProtocolError::InvalidLength {
            field: "header",
            actual,
            expected: 76,
        })
    }

    /// Decodes a strict 32-byte (64 hex chars) 256-bit target.
    pub fn decode_target_hex(hex_str: &str) -> Result<[u8; 32], ProtocolError> {
        let bytes = hex::decode(hex_str.trim()).map_err(|e| ProtocolError::InvalidHex {
            field: "target",
            detail: e.to_string(),
        })?;
        let actual = bytes.len();
        bytes.try_into().map_err(|_| ProtocolError::InvalidLength {
            field: "target",
            actual,
            expected: 32,
        })
    }
}

/// CPU `pow_ref`-verified candidate share ready for `mining.submit` encoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedShare {
    pub pci_bus_id: PciBusId,
    pub job_id: String,
    pub job_generation: u64,
    pub plain_proof: PlainProof,
    pub reported_hs: f64,
}

/// Pool anti-bot `pearl.challenge` task dispatched to the GPU BLAKE3 solver.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChallengeTask {
    pub challenge_id: u64,
    pub seed_hex: String,
    pub seed_bytes: Vec<u8>,
    pub difficulty: u64,
}

impl ChallengeTask {
    /// Validates and constructs a [`ChallengeTask`] (`1..=256 B` valid hex seed, `difficulty <= 64`).
    pub fn new(challenge_id: u64, seed_hex: &str, difficulty: u64) -> Result<Self, ProtocolError> {
        if difficulty > 64 {
            return Err(ProtocolError::InvalidChallengeDifficulty { difficulty });
        }
        let normalized = seed_hex.trim().to_ascii_lowercase();
        let seed_bytes = hex::decode(&normalized).map_err(|e| ProtocolError::InvalidHex {
            field: "challenge.seed",
            detail: e.to_string(),
        })?;
        if seed_bytes.is_empty() || seed_bytes.len() > 256 {
            return Err(ProtocolError::InvalidLength {
                field: "challenge.seed",
                actual: seed_bytes.len(),
                expected: 32,
            });
        }
        Ok(Self {
            challenge_id,
            seed_hex: normalized,
            seed_bytes,
            difficulty,
        })
    }
}

/// Completed `pearl.challenge_response` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChallengeSolution {
    pub challenge_id: u64,
    pub seed_hex: String,
    pub nonce: u64,
    pub hash_hex: String,
}

/// Expands a Bitcoin/Pearl compact 32-bit `nbits` value into a 256-bit big-endian target.
pub fn nbits_to_target_be(nbits: u32) -> Result<[u8; 32], ProtocolError> {
    let exponent = (nbits >> 24) as usize;
    let mantissa = nbits & 0x007f_ffff;
    let is_negative = (nbits & 0x0080_0000) != 0;

    if is_negative && mantissa != 0 {
        return Err(ProtocolError::InvalidNbits {
            nbits,
            reason: "negative target mantissa",
        });
    }

    let mut target = [0u8; 32];
    if mantissa == 0 || exponent == 0 {
        return Ok(target);
    }

    if exponent <= 3 {
        let shifted = mantissa >> (8 * (3 - exponent));
        target[29] = ((shifted >> 16) & 0xff) as u8;
        target[30] = ((shifted >> 8) & 0xff) as u8;
        target[31] = (shifted & 0xff) as u8;
        return Ok(target);
    }

    let b0 = ((mantissa >> 16) & 0xff) as u8;
    let b1 = ((mantissa >> 8) & 0xff) as u8;
    let b2 = (mantissa & 0xff) as u8;

    // Position of the 3 mantissa bytes (b0, b1, b2) in a 32-byte big-endian array:
    // byte index = 32 - exponent + {0, 1, 2}.
    let bytes = [b0, b1, b2];
    for (i, &byte) in bytes.iter().enumerate() {
        if byte == 0 {
            continue;
        }
        let pos_from_end = exponent.saturating_sub(i);
        if pos_from_end > 32 {
            return Err(ProtocolError::InvalidNbits {
                nbits,
                reason: "target overflows 256 bits",
            });
        }
        target[32 - pos_from_end] = byte;
    }

    Ok(target)
}

/// Converts a positive finite pool share difficulty to a 256-bit big-endian target.
///
/// Uses canonical Stratum diff-1 target `0x00000000ffff0000...0000` (`0xffff * 2^208`),
/// so `difficulty_to_target_be(1.0) == nbits_to_target_be(0x1d00ffff)`.
pub fn difficulty_to_target_be(diff: f64) -> Result<[u8; 32], ProtocolError> {
    if !diff.is_finite() || diff <= 0.0 {
        return Err(ProtocolError::InvalidDifficulty {
            difficulty: diff.to_string(),
        });
    }

    // diff-1 target = 0xffff * 2^208.
    // Compute scaled = 0xffff_f64 / diff = mantissa * 2^(exp_2), then total bit shift = exp_2 + 208.
    let ratio = (0xffffu64 as f64) / diff;
    if !ratio.is_finite() {
        return Ok([0xff; 32]);
    }
    let bits = ratio.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    let (sig_u64, exp2): (u64, i32) = if raw_exp == 0 {
        if frac == 0 {
            return Ok([0u8; 32]);
        }
        (frac, -1022 - 52)
    } else {
        (frac | (1u64 << 52), raw_exp - 1023 - 52)
    };

    // Value = sig_u64 * 2^(exp2 + 208).
    let total_shift = exp2 + 208;
    // Highest set bit index of sig_u64 is at most 52; check if value >= 2^256.
    let leading_bit = 63 - sig_u64.leading_zeros() as i32;
    if total_shift + leading_bit >= 256 {
        return Ok([0xff; 32]);
    }
    if total_shift + leading_bit < 0 {
        return Ok([0u8; 32]);
    }

    // Place sig_u64 into 4 big-endian u64 limbs (limb 0 = bits 192..255, limb 3 = bits 0..63).
    let mut limbs = [0u64; 4];
    for bit_idx in 0..=leading_bit {
        if (sig_u64 >> bit_idx) & 1 != 0 {
            let dst_bit = total_shift + bit_idx;
            if (0..256).contains(&dst_bit) {
                let limb_from_lsb = (dst_bit / 64) as usize;
                let bit_in_limb = (dst_bit % 64) as u32;
                limbs[3 - limb_from_lsb] |= 1u64 << bit_in_limb;
            }
        }
    }

    let mut out = [0u8; 32];
    for (i, limb) in limbs.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&limb.to_be_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_uri_accepts_valid_and_rejects_proprietary_schemes() {
        let tcp = PoolUri::parse("stratum+tcp://127.0.0.1:3333").unwrap();
        assert_eq!(tcp.scheme, PoolScheme::StratumTcp);
        assert!(!tcp.scheme.uses_tls());
        assert!(tcp.is_ip_literal());
        assert!(!tcp.is_single_label_or_local());
        assert_eq!(tcp.display_url(), "stratum+tcp://127.0.0.1:3333");

        let ssl = PoolUri::parse("stratum+ssl://prl.kryptex.network:8048").unwrap();
        assert!(ssl.scheme.uses_tls());
        assert!(ssl.scheme.verify_tls());
        assert!(!ssl.is_ip_literal());
        assert!(!ssl.is_single_label_or_local());

        let insec = PoolUri::parse("stratum+ssl-insecure://[::1]:4444").unwrap();
        assert!(insec.scheme.uses_tls());
        assert!(!insec.scheme.verify_tls());
        assert!(insec.is_ip_literal());
        assert_eq!(insec.display_url(), "stratum+ssl-insecure://[::1]:4444");

        let local = PoolUri::parse("stratum+tcp://pool.local:3333").unwrap();
        assert!(local.is_single_label_or_local());

        let single = PoolUri::parse("stratum+tcp://myrig:3333").unwrap();
        assert!(single.is_single_label_or_local());

        for bad in [
            "stratum+proprietary://example.com:3333",
            "stratum+sv2://example.com:3333",
            "quic://example.com:3333",
            "http://example.com:3333",
            "example.com:3333",
            "stratum+tcp://example.com:0",
            "stratum+tcp://example.com:99999",
            "stratum+tcp://:3333",
            "stratum+tcp://example.com",
            "stratum+tcp://::1:3333",
        ] {
            assert!(PoolUri::parse(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn pool_identity_cases_a_b_c() {
        // Case A: user contains '.' or '/' -> never append worker.
        let a1 = PoolIdentity::resolve("wallet.rig1", Some("override")).unwrap();
        assert_eq!(a1.effective_wallet, "wallet.rig1");
        assert_eq!(a1.wire_worker, "override");
        assert_eq!(a1.raw_user, "wallet.rig1");
        assert_eq!(a1.raw_worker.as_deref(), Some("override"));

        let a2 = PoolIdentity::resolve("wallet/rig2", None).unwrap();
        assert_eq!(a2.effective_wallet, "wallet/rig2");
        assert_eq!(a2.wire_worker, "");

        // Case B: user lacks '.' and '/', non-empty worker -> wallet.worker.
        let b = PoolIdentity::resolve("prl1qwallet", Some("ada01")).unwrap();
        assert_eq!(b.effective_wallet, "prl1qwallet.ada01");
        assert_eq!(b.wire_worker, "ada01");
        assert_eq!(b.raw_user, "prl1qwallet");

        // Case C: user lacks '.' and '/', unset/empty worker.
        let c = PoolIdentity::resolve("prl1qwallet", Some("")).unwrap();
        assert_eq!(c.effective_wallet, "prl1qwallet");
        assert_eq!(c.wire_worker, "");
        assert_eq!(c.raw_worker, None);

        // Rejects empty user and whitespace in worker.
        assert!(PoolIdentity::resolve("", None).is_err());
        assert!(PoolIdentity::resolve("prl1qwallet", Some("bad worker")).is_err());
        assert!(PoolIdentity::resolve("prl1qwallet", Some("tab\tworker")).is_err());
    }

    #[test]
    fn pearl_mining_params_validation() {
        let def = PearlMiningParams::default_arch();
        assert_eq!(def.m, 4_097);
        assert_eq!(def.search_m(), 4_096);
        assert!(def.validate().is_ok());

        let compact = PearlMiningParams {
            m: 129,
            n: 256,
            k: 2048,
            rank: 128,
            rows_pattern: 16,
            cols_pattern: 16,
        };
        assert_eq!(compact.search_m(), 128);
        assert!(compact.validate().is_ok());

        let mut bad_m = def;
        bad_m.m = 1;
        assert!(bad_m.validate().is_err());

        let mut bad_n = def;
        bad_n.n = 128;
        assert!(bad_n.validate().is_err());

        let mut bad_k = def;
        bad_k.k = 65_536 + 128;
        assert!(bad_k.validate().is_err());

        let mut small_k = def;
        small_k.k = 1024;
        assert!(small_k.validate().is_err());

        let mut bad_rank = def;
        bad_rank.rank = 256;
        assert!(bad_rank.validate().is_err());

        let mut bad_pat = def;
        bad_pat.rows_pattern = 1;
        assert!(bad_pat.validate().is_err());
    }

    #[test]
    fn plain_proof_structure_and_bincode_layout() {
        let mk_mat = |rows: Vec<usize>, leaves: Vec<usize>| MatrixMerkleProof {
            proof: MerkleProof {
                leaf_data: vec![[0x11u8; 1024]; leaves.len()],
                leaf_indices: leaves,
                total_leaves: 4,
                root: [0x22u8; 32],
                siblings: vec![[0x33u8; 32]],
            },
            row_indices: rows,
        };

        let valid = PlainProof {
            m: 129,
            n: 256,
            k: 2048,
            noise_rank: 128,
            a: mk_mat(vec![0, 1], vec![0, 1]),
            bt: mk_mat(vec![0, 1], vec![0, 1]),
            moe: None,
        };
        assert!(valid.validate_structure().is_ok());
        assert_eq!(SeedDerivation::from_cert_version(3), SeedDerivation::Salted);
        assert_eq!(SeedDerivation::from_cert_version(2), SeedDerivation::Legacy);

        // Verify exact bincode 1.3 little-endian fixed-int wire layout:
        // 4 x u64 header, 8-byte LE `1024u64` prefix before each chunk, raw 32-byte root/siblings
        // with no inner length prefix, and trailing `0x00` Option::None tag for `moe`.
        let raw = encode_plain_proof_bincode(&valid).unwrap();
        let mut expected_golden = Vec::new();
        for hdr in [129u64, 256, 2048, 128] {
            expected_golden.extend_from_slice(&hdr.to_le_bytes());
        }
        for _ in 0..2 {
            expected_golden.extend_from_slice(&2u64.to_le_bytes()); // leaf_data.len()
            for _ in 0..2 {
                expected_golden.extend_from_slice(&1024u64.to_le_bytes()); // chunk len prefix
                expected_golden.extend_from_slice(&[0x11u8; 1024]);
            }
            expected_golden.extend_from_slice(&2u64.to_le_bytes()); // leaf_indices.len()
            expected_golden.extend_from_slice(&0u64.to_le_bytes());
            expected_golden.extend_from_slice(&1u64.to_le_bytes());
            expected_golden.extend_from_slice(&4u64.to_le_bytes()); // total_leaves
            expected_golden.extend_from_slice(&[0x22u8; 32]); // root (no len prefix)
            expected_golden.extend_from_slice(&1u64.to_le_bytes()); // siblings.len()
            expected_golden.extend_from_slice(&[0x33u8; 32]); // sibling (no inner len prefix)
            expected_golden.extend_from_slice(&2u64.to_le_bytes()); // row_indices.len()
            expected_golden.extend_from_slice(&0u64.to_le_bytes());
            expected_golden.extend_from_slice(&1u64.to_le_bytes());
        }
        expected_golden.push(0x00); // moe = None
        assert_eq!(raw.len(), 4433);
        assert_eq!(raw, expected_golden);
        assert_eq!(*raw.last().unwrap(), 0x00);

        let decoded = decode_plain_proof_bincode(&raw, raw.len()).unwrap();
        assert_eq!(decoded, valid);

        // Enforce max_bytes cap and reject trailing bytes.
        assert!(decode_plain_proof_bincode(&raw, raw.len() - 1).is_err());
        let mut with_trailing = raw.clone();
        with_trailing.push(0x00);
        assert!(decode_plain_proof_bincode(&with_trailing, with_trailing.len()).is_err());

        // Reject invalid Option discriminant for `moe`.
        let mut bad_tag = raw.clone();
        *bad_tag.last_mut().unwrap() = 0x02;
        assert!(decode_plain_proof_bincode(&bad_tag, bad_tag.len()).is_err());

        // Reject wrong inner leaf chunk length prefix (1023 instead of 1024).
        let mut bad_chunk = raw.clone();
        bad_chunk[40..48].copy_from_slice(&1023u64.to_le_bytes());
        assert!(decode_plain_proof_bincode(&bad_chunk, bad_chunk.len()).is_err());

        // Reject crafted huge Vec length prefix without OOM allocation.
        let mut huge_vec = Vec::new();
        for v in [128u64, 128, 2048, 128, u64::MAX] {
            huge_vec.extend_from_slice(&v.to_le_bytes());
        }
        assert!(decode_plain_proof_bincode(&huge_vec, 8 * 1024 * 1024).is_err());

        // Reject truncated payload.
        assert!(decode_plain_proof_bincode(&raw[..raw.len() - 1], raw.len()).is_err());

        // Roundtrip `moe: Some(...)` with exact bincode 1.3 tag/field layout.
        let mut with_moe = valid.clone();
        with_moe.moe = Some(MoEProofParams {
            e: 8,
            top_k: 2,
            expert_idx: 0x0102,
            routing_end_offsets: vec![10, 20],
            inner_a_rows: vec![3, 7],
            routing_proof: MerkleProof {
                leaf_data: vec![[0x44u8; 1024]],
                leaf_indices: vec![0],
                total_leaves: 1,
                root: [0x55u8; 32],
                siblings: vec![],
            },
        });
        let moe_raw = encode_plain_proof_bincode(&with_moe).unwrap();
        assert_eq!(moe_raw[raw.len() - 1], 0x01);
        assert_eq!(
            &moe_raw[raw.len() + 16..raw.len() + 18],
            &0x0102u16.to_le_bytes()
        );
        let moe_decoded = decode_plain_proof_bincode(&moe_raw, moe_raw.len()).unwrap();
        assert_eq!(moe_decoded, with_moe);

        let mut bad_unsorted = valid.clone();
        bad_unsorted.a.row_indices = vec![2, 1];
        assert!(bad_unsorted.validate_structure().is_err());

        let mut bad_k = valid.clone();
        bad_k.k = 512;
        assert!(bad_k.validate_structure().is_err());
    }

    #[test]
    fn nbits_and_difficulty_target_parity() {
        let diff1_nbits = nbits_to_target_be(0x1d00ffff).unwrap();
        let diff1_float = difficulty_to_target_be(1.0).unwrap();
        assert_eq!(diff1_nbits, diff1_float);
        assert_eq!(diff1_nbits[4], 0xff);
        assert_eq!(diff1_nbits[5], 0xff);
        assert_eq!(diff1_nbits[3], 0x00);
        assert_eq!(diff1_nbits[6], 0x00);

        let diff2 = difficulty_to_target_be(2.0).unwrap();
        assert_eq!(diff2[4], 0x7f);
        assert_eq!(diff2[5], 0xff);
        assert_eq!(diff2[6], 0x80);

        assert!(difficulty_to_target_be(0.0).is_err());
        assert!(difficulty_to_target_be(-1.0).is_err());
        assert!(difficulty_to_target_be(f64::NAN).is_err());
        assert!(nbits_to_target_be(0x1d80ffff).is_err());
    }

    #[test]
    fn strided_16x12_pattern_spec_and_cert_version_guards() {
        let rows = PeriodicPatternSpec::strided_16_rows();
        assert_eq!(
            rows.indices(),
            vec![0, 1, 8, 9, 32, 33, 40, 41, 64, 65, 72, 73, 96, 97, 104, 105]
        );
        assert_eq!(rows.len(), 16);
        assert!(rows.validate().is_ok());

        let cols = PeriodicPatternSpec::strided_12_cols();
        assert_eq!(
            cols.indices(),
            vec![0, 1, 64, 65, 128, 129, 192, 193, 256, 257, 320, 321]
        );
        assert_eq!(cols.len(), 12);
        assert!(cols.validate().is_ok());

        let cfg = PearlMiningConfig::gen_16x12();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.rows_pattern_spec, Some(rows));
        assert_eq!(cfg.cols_pattern_spec, Some(cols));

        // Scalar params default to contiguous specs when pattern specs are omitted.
        let scalar_cfg = PearlMiningParams::gen_16x12().into_mining_config();
        assert_eq!(scalar_cfg.rows_pattern_spec, None);
        assert_eq!(scalar_cfg.cols_pattern_spec, None);
        assert_eq!(
            scalar_cfg.effective_rows_pattern().indices(),
            (0..16).collect::<Vec<u32>>()
        );

        let mut bad_rank = PearlMiningParams::gen_16x12();
        bad_rank.rank = 64;
        assert!(bad_rank.validate().is_err());

        assert_eq!(
            SeedDerivation::try_from_cert_version(2).unwrap(),
            SeedDerivation::Legacy
        );
        assert_eq!(
            SeedDerivation::try_from_cert_version(3).unwrap(),
            SeedDerivation::Salted
        );
        assert!(matches!(
            SeedDerivation::try_from_cert_version(4),
            Err(ProtocolError::UnsupportedCertVersion {
                cert_version: 4,
                max_supported: 3
            })
        ));
    }

    #[test]
    fn amd_strided_8x16_pattern_specs_validate_and_match_indices() {
        let r2_rows = PeriodicPatternSpec::strided_rdna2_8_rows();
        assert_eq!(r2_rows.len(), 8);
        assert_eq!(r2_rows.indices(), vec![0, 1, 2, 3, 64, 65, 66, 67]);
        assert!(r2_rows.validate().is_ok());

        let r2_cols = PeriodicPatternSpec::strided_rdna2_16_cols();
        assert_eq!(r2_cols.len(), 16);
        assert_eq!(
            r2_cols.indices(),
            vec![0, 1, 2, 3, 64, 65, 66, 67, 128, 129, 130, 131, 192, 193, 194, 195]
        );
        assert!(r2_cols.validate().is_ok());

        let r34_rows = PeriodicPatternSpec::strided_rdna34_8_rows();
        assert_eq!(r34_rows.len(), 8);
        assert_eq!(r34_rows.indices(), vec![0, 16, 32, 48, 64, 80, 96, 112]);
        assert!(r34_rows.validate().is_ok());

        let r3_cols = PeriodicPatternSpec::strided_rdna3_16_cols();
        assert_eq!(r3_cols.len(), 16);
        assert_eq!(
            r3_cols.indices(),
            (0..16).map(|i| i * 2).collect::<Vec<u32>>()
        );
        assert!(r3_cols.validate().is_ok());

        let r4_cols = PeriodicPatternSpec::strided_rdna4_16_cols();
        assert_eq!(r4_cols.len(), 16);
        assert_eq!(
            r4_cols.indices(),
            vec![0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 49, 50, 51]
        );
        assert!(r4_cols.validate().is_ok());

        let p_8x16 = PearlMiningParams {
            m: 4_097,
            n: 262_144,
            k: 8_192,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        let cfg_r2 = PearlMiningConfig::with_strided_rdna2_8x16(p_8x16);
        assert!(cfg_r2.validate().is_ok());
        assert!(cfg_r2.is_strided_rdna2_8x16());
        assert!(!cfg_r2.is_strided_rdna3_8x16());

        let cfg_r3 = PearlMiningConfig::with_strided_rdna3_8x16(p_8x16);
        assert!(cfg_r3.validate().is_ok());
        assert!(cfg_r3.is_strided_rdna3_8x16());

        let cfg_r4 = PearlMiningConfig::with_strided_rdna4_8x16(p_8x16);
        assert!(cfg_r4.validate().is_ok());
        assert!(cfg_r4.is_strided_rdna4_8x16());
    }
}
