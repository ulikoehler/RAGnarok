//! Child-process reaping for spawned test services.
//!
//! Test binaries exit without running destructors for `'static`
//! harness state, which would orphan the postgres/qdrant child
//! processes. Two mechanisms cover this:
//!
//! 1. an `atexit` handler (registered once) SIGTERMs every recorded
//!    pid on normal process exit — covers the overwhelmingly common
//!    case of a finished `cargo test` run;
//! 2. a pidfile in the cache dir that the next harness init sweeps —
//!    covers SIGKILL/crash orphans from previous runs.

#[cfg(unix)]
use std::sync::{Mutex, Once};

#[cfg(unix)]
static PIDS: Mutex<Vec<i32>> = Mutex::new(Vec::new());
#[cfg(unix)]
static INIT: Once = Once::new();

#[cfg(unix)]
fn kill_pid(pid: i32, sig: i32) {
    // SAFETY: kill(2) on a pid we spawned; ESRCH (already dead) is fine.
    unsafe {
        libc::kill(pid, sig);
    }
}

#[cfg(not(unix))]
fn kill_pid(_pid: i32, _sig: i32) {}

#[cfg(unix)]
extern "C" fn atexit_reap() {
    if let Ok(pids) = PIDS.lock() {
        for &pid in pids.iter() {
            kill_pid(pid, libc::SIGTERM);
        }
    }
}

/// Register the atexit reaper (idempotent) and record `pid` for cleanup.
pub fn track(pid: i32) {
    #[cfg(unix)]
    {
        INIT.call_once(|| {
            // SAFETY: atexit with a plain fn pointer; runs at process exit.
            unsafe {
                libc::atexit(atexit_reap);
            }
        });
        if let Ok(mut pids) = PIDS.lock() {
            pids.push(pid);
        }
    }
    #[cfg(not(unix))]
    let _ = pid;
}

/// Kill any pids left behind by previous (crashed/killed) runs.
/// `pidfile` is read for stale pids, then removed.
pub fn sweep_stale(pidfile: &std::path::Path) {
    let Ok(content) = std::fs::read_to_string(pidfile) else {
        return;
    };
    for line in content.lines() {
        if let Ok(pid) = line.trim().parse::<i32>() {
            kill_pid(pid, SIGTERM_CONST);
        }
    }
    let _ = std::fs::remove_file(pidfile);
}

/// Append `pid` to the on-disk pidfile so a future run can sweep it.
pub fn record_pidfile(pidfile: &std::path::Path, pid: i32) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(pidfile)
    {
        let _ = writeln!(f, "{pid}");
    }
}

#[cfg(unix)]
const SIGTERM_CONST: i32 = libc::SIGTERM;
#[cfg(not(unix))]
const SIGTERM_CONST: i32 = 15;
