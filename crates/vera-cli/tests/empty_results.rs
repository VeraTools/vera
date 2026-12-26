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

#[test]
fn empty_results_are_explained_on_stderr_only() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    std::fs::write(root.join("lib.rs"), "fn target() {}\n").unwrap();
    assert!(
        vera(root, &["index", ".", "--full-text-only"])
            .status
            .success()
    );
    for command in [
        vec!["search", "target"],
        vec!["grep", "target"],
        vec!["structural", "definitions", "target"],
    ] {
        let run = |extra: &[&str]| {
            let output = vera(root, &[&command, extra].concat());
            assert!(output.status.success(), "{command:?} {extra:?}");
            (
                String::from_utf8(output.stdout).unwrap(),
                String::from_utf8(output.stderr).unwrap(),
            )
        };
        let (stdout, stderr) = run(&["--lang", "RUST"]);
        assert!(stdout.contains("target"), "{command:?}");
        assert!(!stderr.contains("No results"), "{command:?}: {stderr}");

        let (stdout, stderr) = run(&["--lang", "python"]);
        assert_eq!(stdout, "", "{command:?}");
        assert!(stderr.contains("No results found."), "{command:?}");
        assert!(!stderr.contains("not a language"), "{command:?}: {stderr}");

        let (stdout, stderr) = run(&["--lang", "pyton", "--json"]);
        assert_eq!(stdout.trim(), "[]", "{command:?}");
        assert!(!stderr.contains("No results found."), "{command:?}");
        assert!(stderr.contains("`pyton` is not a language"), "{command:?}");
    }
}
