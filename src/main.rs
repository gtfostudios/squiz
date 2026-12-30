//! `squiz` binary entrypoint — CLI, loopback HTTP API daemon, and stdio MCP server.

#![forbid(unsafe_code)]

use clap::Parser;

use squiz::cli::{
    run_convert_cli, run_init, run_selftest, run_setup, run_status, Cli, Commands, ConvertCliOpts,
};
use squiz::config::AppConfig;
use squiz::mcp::run_mcp_stdio;
use squiz::server::run_server;

fn build_tokio_runtime() -> Result<tokio::runtime::Runtime, String> {
    // Lean 2-worker async runtime for loopback HTTP/MCP/setup (avoids 4-32 idle worker threads)
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("Failed initializing Tokio runtime: {e}"))
}

fn main() {
    let cli = Cli::parse();
    let cfg_path = cli.config.as_deref();

    let result: Result<(), String> = match cli.command {
        None => AppConfig::load(cfg_path, None, None, None, None)
            .and_then(|cfg| build_tokio_runtime()?.block_on(run_server(cfg))),
        Some(Commands::Serve {
            host,
            port,
            lib_dir,
            models_dir,
        }) => AppConfig::load(
            cfg_path,
            host.as_deref(),
            port,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        )
        .and_then(|cfg| build_tokio_runtime()?.block_on(run_server(cfg))),
        Some(Commands::Convert {
            file,
            mode,
            pages,
            json,
            chunks,
            plain_text,
            boxes,
            frontmatter,
            single_column,
            out,
            out_dir,
            incremental,
            jobs,
            strict,
            lib_dir,
            models_dir,
        }) => match AppConfig::load(
            cfg_path,
            None,
            None,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        ) {
            Ok(cfg) => run_convert_cli(
                &cfg,
                &file,
                &ConvertCliOpts {
                    mode_raw: mode,
                    pages,
                    as_json: json,
                    include_chunks: chunks,
                    include_plain_text: plain_text,
                    include_boxes: boxes,
                    frontmatter,
                    single_column,
                    out_path: out,
                    out_dir,
                    incremental,
                    jobs,
                    strict,
                },
            ),
            Err(e) => Err(e),
        },
        Some(Commands::Setup {
            dir,
            lang,
            skip_libs,
            skip_models,
            dry_run,
            force,
            allow_unverified,
        }) => build_tokio_runtime().and_then(|rt| {
            rt.block_on(run_setup(
                &dir,
                &lang,
                skip_libs,
                skip_models,
                dry_run,
                force,
                allow_unverified,
            ))
        }),
        Some(Commands::Init { output, force }) => run_init(&output, force),
        Some(Commands::Selftest {
            dir,
            lib_dir,
            models_dir,
        }) => match AppConfig::load(
            cfg_path,
            None,
            None,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        ) {
            Ok(cfg) => run_selftest(&cfg, &dir),
            Err(e) => Err(e),
        },
        Some(Commands::Status { url, json }) => {
            build_tokio_runtime().and_then(|rt| rt.block_on(run_status(&url, json)))
        }
        Some(Commands::Mcp {
            roots,
            lib_dir,
            models_dir,
        }) => AppConfig::load(
            cfg_path,
            None,
            None,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        )
        .and_then(|cfg| build_tokio_runtime()?.block_on(run_mcp_stdio(cfg, roots))),
    };

    if let Err(err) = result {
        eprintln!("[squiz] Error: {err}");
        std::process::exit(1);
    }
}
