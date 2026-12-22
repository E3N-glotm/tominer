//! The legacy supervisor never sees a v4 job. On Unix, replace this process
//! so cancellation, signals and exit status reach the actual GPU owner.
use std::path::PathBuf;
use std::process::Command;

const BACKEND: &str = include_str!("../../../fp8/worker.py");

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// Python interpreter in the pinned Pearl virtual environment.
    #[cfg_attr(windows, arg(long, default_value = "python"))]
    #[cfg_attr(not(windows), arg(long, default_value = "python3"))]
    python: PathBuf,

    /// Live V4 mode. Absolute path to a local Pearl Gateway Unix socket.
    #[arg(long, conflicts_with_all = ["self_test", "verify"])]
    gateway_socket: Option<PathBuf>,

    /// Bounded GPU self-test on synthetic work. No connection or submission.
    #[arg(long, conflicts_with = "verify")]
    self_test: bool,

    /// Verify a saved gateway submission on CPU using official Pearl bindings.
    #[arg(long)]
    verify: Option<PathBuf>,

    /// Single visible CUDA device index.
    #[arg(long, default_value_t = 0)]
    gpu: u32,

    /// Stop after this many matrix products. Live mode only.
    #[arg(long, requires = "gateway_socket", value_parser = clap::value_parser!(u64).range(1..))]
    steps: Option<u64>,
}

impl Args {
    fn command(self) -> Command {
        let mut cmd = Command::new(self.python);
        cmd.args(["-I", "-B", "-u", "-c", BACKEND, "--gpu"])
            .arg(self.gpu.to_string());
        if let Some(socket) = self.gateway_socket {
            cmd.arg("--gateway-socket").arg(socket);
        } else if self.self_test {
            cmd.arg("--self-test");
        } else if let Some(path) = self.verify {
            cmd.arg("--verify").arg(path);
        }
        if let Some(steps) = self.steps {
            cmd.arg("--steps").arg(steps.to_string());
        }
        cmd
    }
}

pub fn run(args: Args) -> i32 {
    let mut cmd = args.command();
    #[cfg(unix)]
    let error = {
        use std::os::unix::process::CommandExt;
        cmd.exec()
    };
    #[cfg(not(unix))]
    let error = match cmd.status() {
        Ok(status) => return status.code().unwrap_or(1),
        Err(e) => e,
    };
    eprintln!("Cannot launch FP8 backend. Check --python ({error})");
    1
}

#[cfg(test)]
mod tests {
    use crate::cli::{Cli, Commands};
    use clap::Parser;
    use std::path::PathBuf;

    #[test]
    fn fp8_is_opt_in_and_modes_are_exclusive() {
        let cli = Cli::try_parse_from(["tominer", "fp8"]).unwrap();
        let Some(Commands::Fp8(args)) = cli.command else {
            panic!()
        };
        assert!(args.gateway_socket.is_none() && !args.self_test && args.verify.is_none());
        assert_eq!(args.python, PathBuf::from(if cfg!(windows) { "python" } else { "python3" }));
        for conflict in ["--self-test", "--verify=x"] {
            assert!(
                Cli::try_parse_from(["tominer", "fp8", "--gateway-socket=/a", conflict]).is_err()
            );
        }
        assert!(
            Cli::try_parse_from(["tominer", "fp8", "--steps=0", "--gateway-socket=/a"]).is_err()
        );
        assert!(Cli::try_parse_from(["tominer", "fp8", "--steps=2"]).is_err());
        let cli = Cli::try_parse_from([
            "tominer",
            "fp8",
            "--gateway-socket=/a",
            "--steps=2",
            "--gpu=3",
        ])
        .unwrap();
        let Some(Commands::Fp8(args)) = cli.command else {
            panic!()
        };
        assert_eq!(args.steps, Some(2));
        assert_eq!(args.gpu, 3);
    }
}
