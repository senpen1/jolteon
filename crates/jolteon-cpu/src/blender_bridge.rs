//! Evaluate a saved Blender scene in a separate background process and import its GLB.
use crate::loaders::load_glb_file;
use jolteon_ir::{fnv1a_64, Scene};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const EXPORTER: &str = include_str!("blender_export.py");
static JOB_ID: AtomicU64 = AtomicU64::new(0);

fn binary() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("BLENDER_BIN") {
        return Some(path.into());
    }
    let mac = Path::new("/Applications/Blender.app/Contents/MacOS/Blender");
    if mac.is_file() {
        return Some(mac.into());
    }
    let name = if cfg!(windows) {
        "blender.exe"
    } else {
        "blender"
    };
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(name))
        .find(|path| path.is_file())
}

/// Whether file imports can use Blender's evaluated scene rather than native static geometry.
pub fn available() -> bool {
    binary().is_some()
}

struct Job(PathBuf);
impl Drop for Job {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

use std::time::UNIX_EPOCH;

fn fingerprint_dep(path: &Path) -> String {
    match std::fs::metadata(path) {
        Ok(meta) => {
            if meta.is_dir() {
                format!("D\t{}", path.display())
            } else {
                let (secs, nanos) = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| (d.as_secs(), d.subsec_nanos()))
                    .unwrap_or((0, 0));
                format!("F\t{}\t{secs}\t{nanos}\t{}", meta.len(), path.display())
            }
        }
        Err(_) => format!("M\t{}", path.display()),
    }
}

fn cache_deps_valid(deps_manifest: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(deps_manifest) else {
        return true;
    };
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let path_str = match line.split_once('\t') {
            Some(("M" | "D", p)) => p,
            Some(("F", rest)) => {
                let mut parts = rest.splitn(4, '\t');
                let _len = parts.next();
                let _secs = parts.next();
                let _nanos = parts.next();
                match parts.next() {
                    Some(p) => p,
                    None => return false,
                }
            }
            _ => return false,
        };
        if fingerprint_dep(Path::new(path_str)) != line {
            return false;
        }
    }
    true
}

/// Import material slots, evaluated surfaces and the active camera without modifying the blend file.
pub fn load(scene: &mut Scene, path: &Path, alias: &str) -> Result<Vec<usize>, String> {
    let executable = binary().ok_or("install Blender or set BLENDER_BIN to its executable")?;
    // Blender resolves // resources against the spelling of the blend path, including symlinks.
    let path = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let raw = std::fs::read(&path).map_err(|e| e.to_string())?;
    let cache = PathBuf::from(".jolteon_cache");
    std::fs::create_dir_all(&cache).map_err(|e| format!("create Blender cache: {e}"))?;
    let version = std::fs::metadata(&executable)
        .and_then(|m| m.modified())
        .ok();
    let key = format!(
        "{:016x}-{:016x}",
        fnv1a_64(&raw),
        fnv1a_64(
            format!(
                "{}:{:?}:{:?}:{EXPORTER}",
                path.display(),
                executable,
                version
            )
            .as_bytes()
        )
    );
    let cached = cache.join(format!("{key}.glb"));
    let cached_deps = cache.join(format!("{key}.deps"));
    if cached.is_file() && cache_deps_valid(&cached_deps) {
        return load_glb_file(scene, &cached, alias);
    }

    let temp = cache.join(format!(
        ".job-{}-{}",
        std::process::id(),
        JOB_ID.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&temp).map_err(|e| format!("create Blender export job: {e}"))?;
    let job = Job(temp);
    let output = job
        .0
        .canonicalize()
        .map_err(|e| e.to_string())?
        .join("scene.glb");
    let script = output.with_file_name("export.py");
    std::fs::write(&script, EXPORTER).map_err(|e| format!("write Blender exporter: {e}"))?;
    let run = Command::new(&executable)
        .args(["--background", "--factory-startup", "--disable-autoexec"])
        .arg(path)
        .args(["--python-exit-code", "1", "--python"])
        .arg(&script)
        .arg("--")
        .arg(&output)
        .output()
        .map_err(|e| format!("start Blender ({}): {e}", executable.display()))?;
    if !run.status.success() || !output.is_file() {
        let log = format!(
            "{}\n{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        if let Some(reason) = log.lines().rev().find(|line| {
            line.split_once(": ")
                .is_some_and(|(kind, _)| kind != "Error" && kind.ends_with("Error"))
        }) {
            return Err(format!("Blender scene export failed: {reason}"));
        }
        let lines: Vec<_> = log.lines().rev().take(18).collect();
        return Err(format!(
            "Blender scene export failed:\n{}",
            lines.into_iter().rev().collect::<Vec<_>>().join("\n")
        ));
    }
    let objects = load_glb_file(scene, &output, alias)?;
    // Record external dependency fingerprints (existence, size, mtime) so scenes with
    // external textures or stale authoring paths can still reuse the evaluated GLB safely
    // and invalidate automatically whenever any referenced asset changes.
    let deps_raw = std::fs::read_to_string(job.0.join("deps.txt")).unwrap_or_default();
    let manifest: String = deps_raw
        .lines()
        .filter(|l| !l.is_empty())
        .map(|p| {
            let mut fp = fingerprint_dep(Path::new(p));
            fp.push('\n');
            fp
        })
        .collect();
    let temp_deps = job.0.join("deps.manifest");
    if std::fs::write(&temp_deps, manifest).is_ok() {
        let _ = std::fs::rename(&temp_deps, &cached_deps);
        if let Err(e) = std::fs::rename(&output, &cached) {
            if !cached.is_file() {
                return Err(format!("publish Blender cache: {e}"));
            }
        }
    }
    Ok(objects)
}
