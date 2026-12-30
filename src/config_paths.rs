//! Cross-OS 4-tier configuration path discovery and atomic config write-back.

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Origin of a discovered configuration file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigSource {
    Explicit(PathBuf),
    LocalWorkingDir(PathBuf),
    UserConfigDir(PathBuf),
    SystemEtc(PathBuf),
}

impl ConfigSource {
    pub fn path(&self) -> &Path {
        match self {
            Self::Explicit(p)
            | Self::LocalWorkingDir(p)
            | Self::UserConfigDir(p)
            | Self::SystemEtc(p) => p,
        }
    }
}

fn env_non_empty(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.trim().is_empty())
}

/// Resolve the current user's home directory across Unix, macOS, and Windows.
pub fn user_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Some(p) = env_non_empty("USERPROFILE") {
            return Some(PathBuf::from(p));
        }
        if let (Some(drive), Some(path)) = (env_non_empty("HOMEDRIVE"), env_non_empty("HOMEPATH")) {
            return Some(PathBuf::from(format!("{drive}{path}")));
        }
        env_non_empty("HOME").map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        env_non_empty("HOME").map(PathBuf::from)
    }
}

/// Resolve `<app>`'s user config directory (`$<APP>_CONFIG_DIR` → OS standard).
pub fn user_config_dir(app: &str) -> Option<PathBuf> {
    let override_key = format!("{}_CONFIG_DIR", app.to_ascii_uppercase().replace('-', "_"));
    if let Some(dir) = env_non_empty(&override_key) {
        return Some(PathBuf::from(dir));
    }
    #[cfg(windows)]
    {
        if let Some(appdata) = env_non_empty("APPDATA") {
            return Some(PathBuf::from(appdata).join(app));
        }
        return user_home_dir().map(|h| h.join("AppData").join("Roaming").join(app));
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = env_non_empty("XDG_CONFIG_HOME") {
            return Some(PathBuf::from(xdg).join(app));
        }
        #[cfg(target_os = "macos")]
        {
            return user_home_dir()
                .map(|h| h.join("Library").join("Application Support").join(app));
        }
        #[cfg(not(target_os = "macos"))]
        {
            user_home_dir().map(|h| h.join(".config").join(app))
        }
    }
}

/// Resolve `<app>`'s user cache directory (`$<APP>_CACHE_DIR` → OS standard).
pub fn user_cache_dir(app: &str) -> Option<PathBuf> {
    let override_key = format!("{}_CACHE_DIR", app.to_ascii_uppercase().replace('-', "_"));
    if let Some(dir) = env_non_empty(&override_key) {
        return Some(PathBuf::from(dir));
    }
    #[cfg(windows)]
    {
        if let Some(local) = env_non_empty("LOCALAPPDATA") {
            return Some(PathBuf::from(local).join(app).join("cache"));
        }
        return user_home_dir().map(|h| h.join("AppData").join("Local").join(app).join("cache"));
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = env_non_empty("XDG_CACHE_HOME") {
            return Some(PathBuf::from(xdg).join(app));
        }
        #[cfg(target_os = "macos")]
        {
            return user_home_dir().map(|h| h.join("Library").join("Caches").join(app));
        }
        #[cfg(not(target_os = "macos"))]
        {
            user_home_dir().map(|h| h.join(".cache").join(app))
        }
    }
}

/// Resolve `<app>`'s user data directory (`$<APP>_DATA_DIR` → OS standard).
pub fn user_data_dir(app: &str) -> Option<PathBuf> {
    let override_key = format!("{}_DATA_DIR", app.to_ascii_uppercase().replace('-', "_"));
    if let Some(dir) = env_non_empty(&override_key) {
        return Some(PathBuf::from(dir));
    }
    #[cfg(windows)]
    {
        if let Some(local) = env_non_empty("LOCALAPPDATA") {
            return Some(PathBuf::from(local).join(app));
        }
        return user_home_dir().map(|h| h.join("AppData").join("Local").join(app));
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = env_non_empty("XDG_DATA_HOME") {
            return Some(PathBuf::from(xdg).join(app));
        }
        #[cfg(target_os = "macos")]
        {
            return user_home_dir()
                .map(|h| h.join("Library").join("Application Support").join(app));
        }
        #[cfg(not(target_os = "macos"))]
        {
            user_home_dir().map(|h| h.join(".local").join("share").join(app))
        }
    }
}

/// Discover the active TOML configuration file following 4-tier precedence:
/// 1. Explicit `--config <path>` (returned directly, even if missing so callers surface a clear error)
/// 2. `./<app>.toml` in `cwd`
/// 3. User config dir `<config_dir>/<app>/config.toml`
/// 4. `/etc/<app>/config.toml` (Unix only)
pub fn discover_config_file(
    app: &str,
    explicit: Option<&Path>,
    cwd: Option<&Path>,
) -> Option<ConfigSource> {
    if let Some(path) = explicit {
        return Some(ConfigSource::Explicit(path.to_path_buf()));
    }

    if let Some(dir) = cwd {
        let local = dir.join(format!("{app}.toml"));
        if local.is_file() {
            return Some(ConfigSource::LocalWorkingDir(local));
        }
    }

    if let Some(user_dir) = user_config_dir(app) {
        let user_file = user_dir.join("config.toml");
        if user_file.is_file() {
            return Some(ConfigSource::UserConfigDir(user_file));
        }
    }

    #[cfg(unix)]
    {
        let etc_file = PathBuf::from("/etc").join(app).join("config.toml");
        if etc_file.is_file() {
            return Some(ConfigSource::SystemEtc(etc_file));
        }
    }

    None
}

/// Atomically write configuration bytes to `dest` via an `O_CREAT|O_EXCL` sibling temp file,
/// setting Unix file permissions (`mode`, e.g. `0o600` or `0o640`), calling `sync_all()`, and
/// renaming into place.
pub fn atomic_write_config(dest: &Path, bytes: &[u8], unix_mode: u32) -> io::Result<()> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config.toml");
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    // Retry a few times to guarantee exclusive creation without colliding with sibling writers.
    let (tmp_path, mut file) = {
        let mut created = None;
        for _ in 0..32 {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".{file_name}.{pid}.{nanos}.{seq}.tmp"));
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(unix_mode);
            }
            match opts.open(&candidate) {
                Ok(f) => {
                    created = Some((candidate, f));
                    break;
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        created.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::AlreadyExists,
                "failed to create unique temporary config file",
            )
        })?
    };

    let write_res = (|| -> io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(unix_mode))?;
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    drop(file);

    if let Err(err) = fs::rename(&tmp_path, dest) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_config_takes_precedence_over_local() {
        let tmp = env::temp_dir().join(format!("gtfo-cfg-path-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let local = tmp.join("demo.toml");
        fs::write(&local, "port = 8080\n").unwrap();

        let explicit = tmp.join("override.toml");
        let found = discover_config_file("demo", Some(&explicit), Some(&tmp)).unwrap();
        assert_eq!(found, ConfigSource::Explicit(explicit));

        let local_found = discover_config_file("demo", None, Some(&tmp)).unwrap();
        assert_eq!(local_found, ConfigSource::LocalWorkingDir(local));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn atomic_write_replaces_target_cleanly() {
        let tmp = env::temp_dir().join(format!("gtfo-cfg-atomic-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let target = tmp.join("service.toml");

        atomic_write_config(&target, b"timeout_ms = 5000\n", 0o600).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "timeout_ms = 5000\n");

        atomic_write_config(&target, b"timeout_ms = 2500\n", 0o600).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "timeout_ms = 2500\n");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&target).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
