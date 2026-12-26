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
//!
//! The pidfile is **shared across concurrent processes** (parallel
//! `cargo test` binaries, eval runs alongside tests), so a sweep must
//! never kill a service whose owner is still alive — that was issue
//! #59: an unrelated harness init SIGTERMing a live qdrant mid-ingest.
//! Entries therefore record `<pid> <owner_pid> <starttime>` and the
//! sweep only kills pids whose recorded owner is dead (verified
//! against `/proc` start time so a recycled pid can't be mistaken for
//! the recorded process).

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

/// `kill(pid, 0)` liveness probe — true when the process exists and is
/// signalable by us (EPERM still means alive).
#[cfg(unix)]
fn pid_alive(pid: i32) -> bool {
    // SAFETY: signal 0 performs error checking only, sends nothing.
    let rc = unsafe { libc::kill(pid, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(not(unix))]
fn pid_alive(_pid: i32) -> bool {
    false
}

/// `/proc/<pid>/stat` field 22 (starttime, jiffies since boot) — a
/// pid-reuse guard. `None` where /proc doesn't exist (macOS etc.); the
/// sweep then relies on the owner-liveness check alone.
#[cfg(target_os = "linux")]
fn proc_starttime(pid: i32) -> Option<u64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // `comm` (field 2) may contain spaces/parens — split after the
    // last ')'. Remaining fields start at field 3 (state), so
    // starttime (field 22) is index 19.
    let after = stat.rsplit_once(')')?.1;
    after
        .split_whitespace()
        .nth(19)
        .and_then(|s| s.parse().ok())
}

#[cfg(not(target_os = "linux"))]
fn proc_starttime(_pid: i32) -> Option<u64> {
    None
}

/// `/proc/<pid>/stat` field 4 (ppid) — used for legacy bare-pid
/// entries where ownership can't be verified: only a process
/// reparented to init (ppid 1) is treated as an orphan.
#[cfg(target_os = "linux")]
fn proc_ppid(pid: i32) -> Option<i32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after = stat.rsplit_once(')')?.1;
    after
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
}

#[cfg(not(target_os = "linux"))]
fn proc_ppid(_pid: i32) -> Option<i32> {
    None
}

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

/// Kill service pids left behind by previous (crashed/killed) runs —
/// but only true orphans. `pidfile` entries are
/// `<pid> <owner_pid> <starttime>`; a pid is reaped iff its recorded
/// owner is dead AND (when both start times are known) the live
/// process's start time still matches the recording. Legacy bare-pid
/// lines (pre-owner format) are reaped only when reparented to init.
/// The file is removed afterwards either way.
pub fn sweep_stale(pidfile: &std::path::Path) {
    let Ok(content) = std::fs::read_to_string(pidfile) else {
        return;
    };
    for line in content.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let Some(Ok(pid)) = fields.first().map(|f| f.parse::<i32>()) else {
            continue;
        };
        match fields.as_slice() {
            [_, owner, start, ..] => {
                let Ok(owner) = owner.parse::<i32>() else {
                    continue;
                };
                if pid_alive(owner) {
                    // A live process owns this service — a concurrent
                    // run's instance, not an orphan. Leave it.
                    continue;
                }
                // Owner is gone → orphan. Guard against the service pid
                // having been recycled: when we recorded a start time
                // and can read the current one, they must match.
                if let (Ok(rec), Some(cur)) =
                    (start.parse::<u64>(), proc_starttime(pid))
                {
                    if rec != 0 && rec != cur {
                        continue;
                    }
                }
                kill_pid(pid, SIGTERM_CONST);
            }
            _ => {
                // Legacy bare-pid entry: kill only confirmed orphans.
                if proc_ppid(pid) == Some(1) {
                    kill_pid(pid, SIGTERM_CONST);
                }
            }
        }
    }
    let _ = std::fs::remove_file(pidfile);
}

/// Append `pid` to the on-disk pidfile so a future run can sweep it.
/// Records this process as owner plus the child's start time.
pub fn record_pidfile(pidfile: &std::path::Path, pid: i32) {
    record_pidfile_as(pidfile, pid, std::process::id() as i32);
}

fn record_pidfile_as(pidfile: &std::path::Path, pid: i32, owner: i32) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(pidfile)
    {
        let start = proc_starttime(pid).unwrap_or(0);
        let _ = writeln!(f, "{pid} {owner} {start}");
    }
}

#[cfg(unix)]
const SIGTERM_CONST: i32 = libc::SIGTERM;
#[cfg(not(unix))]
const SIGTERM_CONST: i32 = 15;

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A live child must survive a sweep (its owner — this test
    /// process — is alive); the same pid reaped once the recorded
    /// owner is dead proves orphans still get collected.
    #[test]
    fn sweep_spares_live_owner_and_kills_orphan() {
        let dir = tempfile::tempdir().unwrap();
        let pidfile = dir.path().join("pids");

        let mut child = std::process::Command::new("sleep")
            .arg("300")
            .spawn()
            .expect("spawn sleep");
        let pid = child.id() as i32;

        // Owned by this (live) test process → must NOT be killed.
        record_pidfile(&pidfile, pid);
        sweep_stale(&pidfile);
        assert!(
            pid_alive(pid),
            "sweep killed a service whose owner is still running"
        );

        // Same pid, recorded under a dead owner → orphan → killed.
        let dead = dead_pid();
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&pidfile)
            .unwrap();
        use std::io::Write;
        let start = proc_starttime(pid).unwrap_or(0);
        writeln!(f, "{pid} {dead} {start}").unwrap();
        drop(f);
        sweep_stale(&pidfile);
        // Give the signal a moment, then confirm.
        for _ in 0..50 {
            if !pid_alive(pid) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let _ = child.kill();
        let _ = child.wait();
        assert!(!pid_alive(pid), "orphaned service pid was not reaped");
    }

    /// A pid recycled under a dead owner must NOT be killed when its
    /// start time doesn't match the recording.
    #[test]
    fn sweep_skips_pid_reuse() {
        let dir = tempfile::tempdir().unwrap();
        let pidfile = dir.path().join("pids");
        let mut child = std::process::Command::new("sleep")
            .arg("300")
            .spawn()
            .expect("spawn sleep");
        let pid = child.id() as i32;
        let dead = dead_pid();

        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&pidfile)
            .unwrap();
        use std::io::Write;
        // Recorded start time deliberately wrong (1 jiffy) → mismatch.
        writeln!(f, "{pid} {dead} 1").unwrap();
        drop(f);
        sweep_stale(&pidfile);
        assert!(
            pid_alive(pid),
            "sweep killed a pid whose start time didn't match"
        );
        let _ = child.kill();
        let _ = child.wait();
    }

    /// Spawn-and-reap a trivial child to obtain a pid that was alive
    /// moments ago and is certainly dead now.
    fn dead_pid() -> i32 {
        let mut c = std::process::Command::new("true").spawn().unwrap();
        let pid = c.id() as i32;
        let _ = c.wait();
        pid
    }
}
