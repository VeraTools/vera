use std::path::Path;
use std::process::{Command, Output};

fn vera(home: &Path, args: &[&str]) -> Output {
    let output = Command::new(env!("CARGO_BIN_EXE_vera"))
        .current_dir(home)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("VERA_USER_HOME", home)
        .env("VERA_HOME", home.join("vera-home"))
        .env("CARGO_HOME", home.join("cargo"))
        .env("VERA_NO_UPDATE_CHECK", "1")
        .env("EMBEDDING_MODEL_BASE_URL", "http://127.0.0.1:0/v1")
        .env("EMBEDDING_MODEL_ID", "test-model")
        .env("EMBEDDING_MODEL_API_KEY", "test-key")
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

/// Runs the real setup, so a new file it writes to the data directory fails
/// here unless uninstall recognises it.
#[test]
fn uninstall_removes_everything_a_real_setup_created() {
    let dir = tempfile::tempdir().unwrap();
    let vera_home = dir.path().join("vera-home");
    let setup = ["setup", "--api", "--yes"];

    vera(dir.path(), &setup);
    assert!(vera_home.join("credentials.json").is_file());
    let output = vera(dir.path(), &["uninstall", "--json"]);
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["complete"], true, "{report}");
    assert!(!vera_home.exists());

    vera(dir.path(), &setup);
    std::fs::write(vera_home.join("notes.txt"), "mine").unwrap();
    let output = vera(dir.path(), &["uninstall"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("notes.txt"), "{stderr}");
    assert!(vera_home.join("notes.txt").is_file());
    assert!(vera_home.join("credentials.json").is_file());
}

#[test]
fn removing_the_skill_leaves_no_empty_directories() {
    let dir = tempfile::tempdir().unwrap();
    let skill = dir.path().join(".claude/skills/vera");
    let target = ["--client", "claude", "--scope", "global"];

    vera(dir.path(), &[&["agent", "install"], &target[..]].concat());
    assert!(skill.join("agents").is_dir());
    vera(dir.path(), &[&["agent", "remove"], &target[..]].concat());
    assert!(!skill.exists());
}
