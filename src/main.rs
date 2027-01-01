//! `squiz` binary entrypoint — CLI, loopback HTTP API daemon, and stdio MCP server.

#![forbid(unsafe_code)]

use clap::error::ErrorKind;
use clap::Parser;

use squiz::ai_render::format_ai_error;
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
    let raw_ai_hint = std::env::args_os().any(|a| a == "--ai");
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(err) => {
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) || !raw_ai_hint
            {
                err.exit();
            }
            eprintln!("{}", format_ai_error(&err.to_string(), None));
            std::process::exit(2);
        }
    };
    let as_ai = cli.ai;
    let cfg_path = cli.config.as_deref();
    let pdf_backend = cli.pdf_backend.as_deref();

    let result: Result<(), String> = match cli.command {
        None => AppConfig::load(cfg_path, None, None, None, None)
            .and_then(|cfg| cfg.with_pdf_backend_override(pdf_backend))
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
        .and_then(|cfg| cfg.with_pdf_backend_override(pdf_backend))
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
            top,
            lib_dir,
            models_dir,
        }) => match AppConfig::load(
            cfg_path,
            None,
            None,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        )
        .and_then(|cfg| cfg.with_pdf_backend_override(pdf_backend))
        {
            Ok(cfg) => run_convert_cli(
                &cfg,
                &file,
                &ConvertCliOpts {
                    mode_raw: mode,
                    pages,
                    as_json: json,
                    as_ai,
                    top,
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
                as_ai,
            ))
        }),
        Some(Commands::Init { output, force }) => run_init(&output, force, as_ai),
        Some(Commands::Selftest {
            dir,
            top,
            lib_dir,
            models_dir,
        }) => match AppConfig::load(
            cfg_path,
            None,
            None,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        )
        .and_then(|cfg| cfg.with_pdf_backend_override(pdf_backend))
        {
            Ok(cfg) => run_selftest(&cfg, &dir, as_ai, top),
            Err(e) => Err(e),
        },
        Some(Commands::Status { url, json }) => {
            build_tokio_runtime().and_then(|rt| rt.block_on(run_status(&url, json, as_ai)))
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
        .and_then(|cfg| cfg.with_pdf_backend_override(pdf_backend))
        .and_then(|cfg| build_tokio_runtime()?.block_on(run_mcp_stdio(cfg, roots))),
    };

    if let Err(err) = result {
        if as_ai {
            eprintln!("{}", format_ai_error(&err, None));
        } else {
            eprintln!("[squiz] Error: {err}");
        }
        std::process::exit(1);
    }
}
