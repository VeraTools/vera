//! Vera Evaluation Harness
//!
//! Single-command benchmark runner that produces structured JSON results
//! alongside human-readable summaries.
//!
//! Usage:
//! ```text
//! vera-eval run [--tasks-dir <path>] [--output <path>] [--tool <name>]
//! vera-eval verify-corpus [--corpus <path>]
//! ```

mod lanes;
mod loader;
mod metrics;
mod output;
mod runner;
mod types;
mod vera_adapter;

use anyhow::{Context, Result};
use clap::{ArgAction, Parser, Subcommand};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Parser)]
#[command(name = "vera-eval", about = "Vera evaluation harness")]
#[command(version = env!("CARGO_PKG_VERSION"))]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the benchmark suite and produce evaluation report.
    Run {
        /// Path to the tasks directory (default: eval/tasks/).
        #[arg(long, default_value = "eval/tasks")]
        tasks_dir: PathBuf,

        /// Path to the corpus manifest (default: eval/corpus.toml).
        #[arg(long, default_value = "eval/corpus.toml")]
        corpus: PathBuf,

        /// Output file path for JSON report (default: stdout).
        #[arg(long, short)]
        output: Option<PathBuf>,

        /// Tool adapter to use. `vera-bm25` is the real regression lane; mock tools are for harness self-tests.
        #[arg(long, default_value = "vera-bm25")]
        tool: String,

        /// JSON or TOML file containing one or more model lanes.
        #[arg(long = "lane-spec", alias = "lanes")]
        lane_spec: Option<PathBuf>,

        /// Run only these task IDs. Repeat the flag or separate IDs with commas.
        #[arg(long = "task-id", value_delimiter = ',', action = ArgAction::Append)]
        task_ids: Vec<String>,

        /// Run only these task categories. Repeat the flag or separate values with commas.
        #[arg(long = "category", value_delimiter = ',', action = ArgAction::Append)]
        categories: Vec<String>,

        /// Suppress human-readable summary (JSON only).
        #[arg(long)]
        json_only: bool,

        /// Internal: execute only a single resolved lane by index inside an isolated child process.
        #[arg(long, hide = true)]
        lane_index: Option<usize>,
    },
    /// Verify that corpus repos are cloned at correct SHAs.
    VerifyCorpus {
        /// Path to the corpus manifest.
        #[arg(long, default_value = "eval/corpus.toml")]
        corpus: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Run {
            tasks_dir,
            corpus,
            output,
            tool,
            lane_spec,
            task_ids,
            categories,
            json_only,
            lane_index,
        } => cmd_run(
            &tasks_dir,
            &corpus,
            output.as_deref(),
            &tool,
            lane_spec.as_deref(),
            &task_ids,
            &categories,
            json_only,
            lane_index,
        ),
        Commands::VerifyCorpus { corpus } => cmd_verify_corpus(&corpus),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "The CLI passes independent lane, corpus and task selection arguments to orchestration"
)]
fn cmd_run(
    tasks_dir: &Path,
    corpus_path: &Path,
    output_path: Option<&Path>,
    tool_name: &str,
    lane_spec_path: Option<&Path>,
    task_ids: &[String],
    categories: &[String],
    json_only: bool,
    lane_index: Option<usize>,
) -> Result<()> {
    // Load tasks
    let tasks = loader::load_tasks(tasks_dir)
        .with_context(|| format!("Failed to load tasks from {}", tasks_dir.display()))?;

    if tasks.is_empty() {
        anyhow::bail!("No benchmark tasks found in {}", tasks_dir.display());
    }

    let tasks = filter_tasks(tasks, task_ids, categories)?;

    eprintln!("Loaded {} benchmark tasks", tasks.len());

    let mut failed_lanes: Vec<String> = Vec::new();
    let isolated_child = std::env::var_os("VERA_EVAL_LANE_ISOLATED").is_some();

    let reports = if let Some(path) = lane_spec_path {
        if tool_name != "vera-bm25" {
            anyhow::bail!("--lane-spec cannot be combined with --tool {tool_name}");
        }
        let specs = lanes::load_file(path)?;
        let resolved = lanes::resolve_specs(specs)?;
        if let Some(index) = lane_index {
            let lane = resolved
                .get(index)
                .ok_or_else(|| anyhow::anyhow!("lane index {index} out of bounds"))?;
            vec![run_lane_in_process(tasks, corpus_path, lane)?]
        } else {
            let mut reports = Vec::new();
            for (idx, lane) in resolved.iter().enumerate() {
                eprintln!("Running lane '{}'", lane.name());
                match run_lane_isolated(
                    tasks_dir,
                    corpus_path,
                    Some((path, idx)),
                    None,
                    task_ids,
                    categories,
                    lane,
                    idx,
                ) {
                    Ok(report) => {
                        reports.push(report);
                        if let Some(path) = output_path {
                            output::write_json_reports(&reports, path)?;
                            eprintln!(
                                "JSON report written to {} ({} lane(s) so far)",
                                path.display(),
                                reports.len()
                            );
                        }
                    }
                    Err(err) => {
                        eprintln!("lane '{}' failed: {err:#}", lane.name());
                        failed_lanes.push(lane.name().to_string());
                    }
                }
            }
            if reports.is_empty() {
                anyhow::bail!("all lanes failed: {}", failed_lanes.join(", "));
            }
            reports
        }
    } else if let Some(spec) = lanes::preset(tool_name) {
        let lane = lanes::resolve(spec)?;
        if isolated_child {
            vec![run_lane_in_process(tasks, corpus_path, &lane)?]
        } else {
            vec![run_lane_isolated(
                tasks_dir,
                corpus_path,
                None,
                Some(tool_name),
                task_ids,
                categories,
                &lane,
                0,
            )?]
        }
    } else if matches!(tool_name, "mock-perfect" | "mock-partial") {
        vec![run_mock(tasks, tool_name)?]
    } else {
        anyhow::bail!(
            "Unknown tool '{}'. Available: vera-bm25, vera-cuda, vera-cpu, vera-potion, vera-blink, mock-perfect, mock-partial; or pass --lane-spec.",
            tool_name
        );
    };

    // Output JSON
    if let Some(path) = output_path {
        output::write_json_reports(&reports, path)?;
        eprintln!("JSON report written to {}", path.display());
    } else if json_only {
        let json = output::reports_to_json(&reports)?;
        println!("{json}");
    }

    // Print human-readable summary
    if !json_only {
        for (index, report) in reports.iter().enumerate() {
            if index > 0 {
                eprintln!("\n{}\n", "=".repeat(80));
            }
            output::print_summary(report, &mut std::io::stderr())?;
        }
    }

    if !failed_lanes.is_empty() {
        anyhow::bail!(
            "{} lane(s) failed: {}",
            failed_lanes.len(),
            failed_lanes.join(", ")
        );
    }

    Ok(())
}

struct TempReportFile(PathBuf);

impl Drop for TempReportFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Run a single lane in a fresh child process whose environment is configured
/// via `Command::env` / `Command::env_remove` instead of mutating process-wide
/// environment variables in a multithreaded runtime.
#[allow(
    clippy::too_many_arguments,
    reason = "Forwards exact CLI run arguments to the isolated child process"
)]
fn run_lane_isolated(
    tasks_dir: &Path,
    corpus_path: &Path,
    lane_spec_and_index: Option<(&Path, usize)>,
    preset_tool: Option<&str>,
    task_ids: &[String],
    categories: &[String],
    lane: &lanes::ResolvedLane,
    seq: usize,
) -> Result<types::EvalReport> {
    let exe = std::env::current_exe().context("failed to resolve vera-eval executable")?;
    let report_file = TempReportFile(
        std::env::temp_dir().join(format!("vera-eval-lane-{}-{seq}.json", std::process::id())),
    );

    let mut cmd = Command::new(exe);
    cmd.arg("run")
        .arg("--tasks-dir")
        .arg(tasks_dir)
        .arg("--corpus")
        .arg(corpus_path)
        .arg("--output")
        .arg(&report_file.0)
        .arg("--json-only")
        .env("VERA_EVAL_LANE_ISOLATED", "1");

    if let Some((spec_path, idx)) = lane_spec_and_index {
        cmd.arg("--lane-spec")
            .arg(spec_path)
            .arg("--lane-index")
            .arg(idx.to_string());
    } else if let Some(tool) = preset_tool {
        cmd.arg("--tool").arg(tool);
    }
    for id in task_ids {
        cmd.arg("--task-id").arg(id);
    }
    for cat in categories {
        cmd.arg("--category").arg(cat);
    }

    let plan = lanes::lane_env_plan(lane);
    plan.apply_to_command(&mut cmd);

    let status = cmd
        .status()
        .with_context(|| format!("failed to spawn isolated lane '{}'", lane.name()))?;
    if !status.success() {
        anyhow::bail!(
            "isolated lane '{}' exited with status {}",
            lane.name(),
            status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "signal".to_string())
        );
    }

    let json = std::fs::read_to_string(&report_file.0).with_context(|| {
        format!(
            "failed to read isolated report for lane '{}' from {}",
            lane.name(),
            report_file.0.display()
        )
    })?;
    let mut report: types::EvalReport = serde_json::from_str(&json).with_context(|| {
        format!(
            "failed to parse isolated report JSON for lane '{}'",
            lane.name()
        )
    })?;
    // Record the parent invocation argv rather than the internal child flags.
    report.version_info.command = std::env::args().collect();
    Ok(report)
}

fn cmd_verify_corpus(corpus_path: &Path) -> Result<()> {
    let manifest = loader::load_corpus(corpus_path)?;
    let repo_root = std::env::current_dir()?;
    let issues = loader::verify_corpus(&manifest, &repo_root)?;

    if issues.is_empty() {
        println!(
            "✓ All {} repos verified at correct SHAs",
            manifest.repos.len()
        );
        for repo in &manifest.repos {
            println!(
                "  {} ({}) → {}",
                repo.name,
                repo.language,
                &repo.commit[..12]
            );
        }
        Ok(())
    } else {
        eprintln!("✗ Corpus verification failed:");
        for issue in &issues {
            eprintln!("  - {issue}");
        }
        eprintln!("\nRun eval/setup-corpus.sh to fix.");
        std::process::exit(1);
    }
}

/// Repo paths, SHAs, and benchmark_root scopes from the corpus manifest.
struct VerifiedCorpus {
    version: u32,
    semble: Option<types::SembleSnapshot>,
    repo_paths: HashMap<String, String>,
    repo_shas: HashMap<String, String>,
    benchmark_roots: HashMap<String, String>,
}

fn load_verified_corpus(corpus_path: &Path) -> Result<VerifiedCorpus> {
    if !corpus_path.exists() {
        anyhow::bail!("Corpus manifest not found at {}", corpus_path.display());
    }

    let manifest = loader::load_corpus(corpus_path)?;
    let repo_root = std::env::current_dir()?;
    let issues = loader::verify_corpus(&manifest, &repo_root)?;
    if !issues.is_empty() {
        anyhow::bail!(
            "Corpus verification failed:\n{}",
            issues
                .into_iter()
                .map(|issue| format!("  - {issue}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    let repo_paths = vera_adapter::repo_paths_from_manifest(&repo_root, &manifest);
    let benchmark_roots = vera_adapter::benchmark_roots_from_manifest(&manifest);
    let repo_shas = manifest
        .repos
        .iter()
        .map(|repo| (repo.name.clone(), repo.commit.clone()))
        .collect();

    Ok(VerifiedCorpus {
        version: manifest.corpus.version,
        semble: manifest.semble,
        repo_paths,
        repo_shas,
        benchmark_roots,
    })
}

/// Filter tasks to only those whose repos are in the corpus manifest.
///
/// When using a subset corpus, tasks for missing repos are dropped so the eval
/// harness can run against any corpus subset. An empty filtered suite is an
/// error because it cannot produce meaningful metrics.
fn filter_tasks_to_corpus(
    tasks: Vec<types::BenchmarkTask>,
    repo_paths: &HashMap<String, String>,
) -> Result<Vec<types::BenchmarkTask>> {
    let before = tasks.len();
    let filtered: Vec<_> = tasks
        .into_iter()
        .filter(|task| repo_paths.contains_key(&task.repo))
        .collect();
    let skipped = before - filtered.len();
    if skipped > 0 {
        eprintln!(
            "Skipped {skipped} tasks referencing repos not in corpus ({} tasks remaining)",
            filtered.len()
        );
    }
    if filtered.is_empty() {
        anyhow::bail!("No benchmark tasks remain after filtering to the corpus");
    }
    Ok(filtered)
}

fn run_lane_in_process(
    tasks: Vec<types::BenchmarkTask>,
    corpus_path: &Path,
    lane: &lanes::ResolvedLane,
) -> Result<types::EvalReport> {
    let corpus = load_verified_corpus(corpus_path)?;
    let tasks = filter_tasks_to_corpus(tasks, &corpus.repo_paths)?;
    let (mut report, evaluated_tasks) = if lane.is_bm25() {
        let vera = vera_adapter::VeraBm25Adapter::new_for_lane(&lane.spec)?;
        let report = runner::run_benchmark_scoped(
            &vera,
            &tasks,
            &corpus.repo_paths,
            &corpus.repo_shas,
            &corpus.benchmark_roots,
        );
        (report, tasks)
    } else {
        let backend = lane.backend.expect("non-BM25 lane must have a backend");
        let vera = vera_adapter::VeraFullAdapter::new_with_options(
            backend,
            lane.rerank(),
            lane.name(),
            &lane.spec,
        )?;
        let report = runner::run_benchmark_scoped(
            &vera,
            &tasks,
            &corpus.repo_paths,
            &corpus.repo_shas,
            &corpus.benchmark_roots,
        );
        (report, tasks)
    };

    let provenance = lane.provenance()?;
    let host_cpu_model = crate::lanes::host_cpu_model();
    runner::attach_provenance(
        &mut report,
        runner::ReportProvenance {
            lane: Some(provenance.clone()),
            task_set: lanes::task_set_identity(&evaluated_tasks),
            config: lane.config_map(&provenance),
            environment: lanes::environment_summary(lane, &host_cpu_model),
            vera_git_sha: vera_git_sha(),
            command: std::env::args().collect(),
            corpus_version: corpus.version,
            semble: corpus.semble,
            host_cpu_model,
        },
    );
    Ok(report)
}

fn run_mock(tasks: Vec<types::BenchmarkTask>, tool_name: &str) -> Result<types::EvalReport> {
    let mut report = match tool_name {
        "mock-perfect" => runner::run_benchmark_with_mock(&runner::MockAdapter::perfect(), &tasks),
        "mock-partial" => {
            runner::run_benchmark_with_mock(&runner::MockAdapter::partial(0.7), &tasks)
        }
        _ => unreachable!("mock tool validated by caller"),
    };
    let host_cpu_model = crate::lanes::host_cpu_model();
    runner::attach_provenance(
        &mut report,
        runner::ReportProvenance {
            lane: None,
            task_set: lanes::task_set_identity(&tasks),
            config: BTreeMap::new(),
            environment: lanes::process_environment_summary(&host_cpu_model),
            vera_git_sha: vera_git_sha(),
            command: std::env::args().collect(),
            corpus_version: 1,
            semble: None,
            host_cpu_model,
        },
    );
    Ok(report)
}

fn filter_tasks(
    tasks: Vec<types::BenchmarkTask>,
    task_ids: &[String],
    categories: &[String],
) -> Result<Vec<types::BenchmarkTask>> {
    if task_ids.is_empty() && categories.is_empty() {
        return Ok(tasks);
    }

    let requested_ids: HashSet<&str> = task_ids.iter().map(String::as_str).collect();
    let requested_categories = categories
        .iter()
        .map(|category| parse_category(category))
        .collect::<Result<HashSet<_>>>()?;
    let known_ids: HashSet<&str> = tasks.iter().map(|task| task.id.as_str()).collect();
    let unknown_ids: Vec<_> = requested_ids.difference(&known_ids).copied().collect();
    if !unknown_ids.is_empty() {
        anyhow::bail!("unknown task ID(s): {}", unknown_ids.join(", "));
    }

    let filtered: Vec<_> = tasks
        .into_iter()
        .filter(|task| {
            let id_match = requested_ids.is_empty() || requested_ids.contains(task.id.as_str());
            let category_match =
                requested_categories.is_empty() || requested_categories.contains(&task.category);
            id_match && category_match
        })
        .collect();
    if filtered.is_empty() {
        anyhow::bail!("No benchmark tasks match the requested filters");
    }
    Ok(filtered)
}

fn parse_category(value: &str) -> Result<types::TaskCategory> {
    match value.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "symbol_lookup" => Ok(types::TaskCategory::SymbolLookup),
        "intent" => Ok(types::TaskCategory::Intent),
        "cross_file" => Ok(types::TaskCategory::CrossFile),
        "config" => Ok(types::TaskCategory::Config),
        "disambiguation" => Ok(types::TaskCategory::Disambiguation),
        other => anyhow::bail!(
            "unknown task category '{other}'; expected symbol_lookup, intent, cross_file, config, or disambiguation"
        ),
    }
}

fn vera_git_sha() -> Option<String> {
    let output = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())?;
    let sha = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!sha.is_empty()).then_some(sha)
}
