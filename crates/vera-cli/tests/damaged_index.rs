use std::path::Path;
use std::process::{Command, Output};

fn vera(root: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_vera"))
        .current_dir(root)
        .env("VERA_HOME", root.join("vera-home"))
        .env("VERA_NO_UPDATE_CHECK", "1")
        .args(args)
        .output()
        .unwrap()
}

fn current_index_check(root: &Path) -> serde_json::Value {
    let output = vera(root, &["doctor", "--json"]);
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    report["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|check| check["name"] == "current-index")
        .unwrap()
        .clone()
}

#[test]
fn damaged_index_files_are_reported_with_a_rebuild_command_that_works() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let source: String = (0..2000)
        .map(|i| format!("fn target_{i}() {{ helper_{i}(); }}\n"))
        .collect();
    std::fs::write(root.join("lib.rs"), source).unwrap();
    let rebuild = ["index", ".", "--replace", "--full-text-only"];
    assert!(vera(root, &rebuild).status.success());
    assert_eq!(current_index_check(root)["status"], "ok");

    let metadata = root.join(".vera/metadata.db");
    let damage: [(&str, &dyn Fn()); 3] = [
        ("header", &|| std::fs::write(&metadata, "garbage").unwrap()),
        ("later pages", &|| {
            let mut bytes = std::fs::read(&metadata).unwrap();
            let middle = bytes.len() / 4096 / 4 * 4096;
            bytes[middle..].fill(0xff);
            std::fs::write(&metadata, bytes).unwrap();
        }),
        ("full-text index", &|| {
            std::fs::write(root.join(".vera/bm25/meta.json"), "garbage").unwrap();
        }),
    ];
    for (name, damage) in damage {
        damage();
        let check = current_index_check(root);
        assert_eq!(check["status"], "warn", "{name}");
        assert!(
            check["detail"].as_str().unwrap().contains("--replace"),
            "{name}: {check}"
        );
        let search = vera(root, &["search", "target_1"]);
        let stderr = String::from_utf8_lossy(&search.stderr);
        assert_eq!(search.status.code(), Some(1), "{name}: {stderr}");
        assert!(stderr.contains("--replace"), "{name}: {stderr}");
        assert!(vera(root, &rebuild).status.success(), "{name}");
        assert_eq!(current_index_check(root)["status"], "ok", "{name}");
    }
}
