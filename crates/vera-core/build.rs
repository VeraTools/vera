use std::path::{Path, PathBuf};

fn emit_header_rerun(dir: &Path) {
    let ts_dir = dir.join("tree_sitter");
    if ts_dir.exists() {
        println!("cargo:rerun-if-changed={}", ts_dir.display());
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "h") {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
}

fn main() {
    let sql_dir = Path::new("../tree-sitter-sql/src");
    let sql_parser = sql_dir.join("parser.c");
    let sql_scanner = sql_dir.join("scanner.cc");
    assert!(
        sql_parser.exists() && sql_scanner.exists(),
        "tree-sitter-sql grammar not found at {}",
        sql_dir.display()
    );
    println!("cargo:rerun-if-changed={}", sql_parser.display());
    println!("cargo:rerun-if-changed={}", sql_scanner.display());
    emit_header_rerun(sql_dir);
    cc::Build::new()
        .include(sql_dir)
        .file(&sql_parser)
        .warnings(false)
        .compile("tree-sitter-sql-parser");

    cc::Build::new()
        .include(sql_dir)
        .file(&sql_scanner)
        .cpp(true)
        .warnings(false)
        .compile("tree-sitter-sql-scanner");

    let proto_dir = Path::new("../tree-sitter-proto/src");
    let proto_parser = proto_dir.join("parser.c");
    assert!(
        proto_parser.exists(),
        "tree-sitter-proto grammar not found at {}",
        proto_dir.display()
    );
    println!("cargo:rerun-if-changed={}", proto_parser.display());
    emit_header_rerun(proto_dir);
    cc::Build::new()
        .include(proto_dir)
        .file(&proto_parser)
        .warnings(false)
        .compile("tree-sitter-proto");

    // These grammars are not tracked in git; scripts/bootstrap-vendored-grammars.sh
    // downloads them. Fail at build-script time instead of at link time.
    for name in ["dockerfile", "astro", "scss", "vue"] {
        let dir = PathBuf::from(format!("../tree-sitter-{name}/src"));
        let parser = dir.join("parser.c");
        let scanner = dir.join("scanner.c");
        assert!(
            parser.exists() && scanner.exists(),
            "tree-sitter-{name} grammar not found. Run scripts/bootstrap-vendored-grammars.sh to download it."
        );
        println!("cargo:rerun-if-changed={}", parser.display());
        println!("cargo:rerun-if-changed={}", scanner.display());
        emit_header_rerun(&dir);
        cc::Build::new()
            .include(&dir)
            .file(&parser)
            .warnings(false)
            .compile(&format!("tree-sitter-{name}-parser"));

        cc::Build::new()
            .include(&dir)
            .file(&scanner)
            .warnings(false)
            .compile(&format!("tree-sitter-{name}-scanner"));
    }
}
