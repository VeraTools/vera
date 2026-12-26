use std::path::Path;
use std::process::{Command, Output};

use vera_core::config::VeraConfig;
use vera_core::embedding::{EmbeddingError, EmbeddingProvider};

fn vera(root: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_vera"));
    for variable in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
    ] {
        command.env_remove(variable);
    }
    command
        .current_dir(root)
        .env("VERA_HOME", root.join("vera-home"))
        .env("VERA_NO_UPDATE_CHECK", "1")
        .env_remove("VERA_BACKEND")
        .env_remove("VERA_LOCAL")
        .env_remove("EMBEDDING_MODEL_BASE_URL")
        .env_remove("EMBEDDING_MODEL_ID")
        .env_remove("EMBEDDING_MODEL_API_KEY")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn commands_share_no_index_guidance_and_resume_hint() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    std::fs::create_dir(root.join(".vera.resume")).unwrap();
    std::fs::write(root.join(".vera.resume/embeddings.db"), []).unwrap();
    for args in [
        vec!["search", "foo"],
        vec!["grep", "foo"],
        vec!["structural", "definitions", "foo"],
        vec!["references", "foo"],
        vec!["overview"],
        vec!["update", "."],
        vec!["watch", "."],
        vec!["stats"],
    ] {
        let output = vera(&root, &args);
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(!output.status.success(), "{args:?}");
        assert!(
            stderr.contains(&vera_core::indexing::missing_index_message(&root)),
            "{args:?}: {stderr}"
        );
    }
    assert!(vera(&root, &["explain-path", "foo.rs"]).status.success());
}

#[test]
fn unconfigured_machine_is_pointed_to_setup() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join("lib.rs"), "fn target() {}\n").unwrap();
    let index = vera(temp.path(), &["index", "."]);
    assert_eq!(index.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&index.stderr);
    assert!(stderr.contains("run `vera setup`"), "{stderr}");
    let doctor = vera(temp.path(), &["doctor"]);
    let stdout = String::from_utf8_lossy(&doctor.stdout);
    assert!(stdout.contains("run `vera setup`"), "{stdout}");
}

#[test]
fn searching_after_indexing_an_empty_directory_does_not_suggest_indexing_again() {
    let temp = tempfile::tempdir().unwrap();
    let repo = temp.path().join("repo");
    std::fs::create_dir(&repo).unwrap();
    let index = ["index", ".", "--full-text-only"];
    assert!(vera(&repo, &index).status.success());
    let search = |expected: &str| {
        let output = vera(&repo, &["search", "foo"]);
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{stderr}");
    };
    search("no indexable files were found");
    std::fs::write(repo.join("lib.rs"), "fn foo() {}\n").unwrap();
    search("Run `vera index .`");
}

struct TestEmbeddings;

impl EmbeddingProvider for TestEmbeddings {
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        Ok(vec![vec![0.5; 8]; texts.len()])
    }

    fn expected_dim(&self) -> Option<usize> {
        Some(8)
    }
}

#[tokio::test]
async fn references_filter_callers_and_callees_with_search_path_semantics() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    for path in ["src/first.rs", "other/second.rs", "tests/third.rs"] {
        let file = root.join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, "fn caller() { target(); }\nfn target() {}\n").unwrap();
    }
    vera_core::indexing::index_repository(root, &TestEmbeddings, &VeraConfig::default(), "test")
        .await
        .unwrap();
    for callees in [false, true] {
        for patterns in [
            vec!["src/**/*.rs".to_string(), "tests".to_string()],
            vec![
                root.join("src").to_string_lossy().into_owned(),
                "tests".to_string(),
            ],
        ] {
            let mut args = vec![
                "references",
                if callees { "caller" } else { "target" },
                "--json",
                "--limit",
                "2",
            ];
            if callees {
                args.push("--callees");
            }
            for pattern in &patterns {
                args.extend(["--path", pattern.as_str()]);
            }
            let output = vera(root, &args);
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let results: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout).unwrap();
            let mut paths: Vec<_> = results
                .iter()
                .map(|result| result["file_path"].as_str().unwrap())
                .collect();
            paths.sort();
            assert_eq!(paths, ["src/first.rs", "tests/third.rs"]);
        }
    }
    let output = vera(&root.join("src"), &["overview", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let overview: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(overview["file_count"], 3);
}
