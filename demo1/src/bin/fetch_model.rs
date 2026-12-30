//! Downloads the model. Reads `HF_TOKEN` from the environment and never stores
//! or prints it. Interrupted downloads resume; finished files are kept.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use ureq::Agent;
use ureq::config::RedirectAuthHeaders;

const HOST: &str = "https://huggingface.co";
const REPO: &str = "meta-llama/Llama-3.2-1B";
const FILES: [&str; 3] = ["config.json", "tokenizer.json", "model.safetensors"];
const MAX_ATTEMPTS: u32 = 20;

#[derive(Parser)]
#[command(about = "Download Llama-3.2-1B. Needs HF_TOKEN in the environment.")]
struct Args {
    /// Where to put the files.
    #[arg(long, env = "DEMO1_MODEL_DIR", default_value = demo1::config::DEFAULT_MODEL_DIR)]
    model_dir: std::path::PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let token = std::env::var("HF_TOKEN").unwrap_or_default();
    let token = token.trim();
    ensure!(!token.is_empty(), "HF_TOKEN is not set in this terminal");
    let auth = format!("Bearer {token}");
    let agent: Agent = Agent::config_builder()
        // The weights redirect to another host, which must not see the token.
        .redirect_auth_headers(RedirectAuthHeaders::SameHost)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(30)))
        .build()
        .into();

    fs::create_dir_all(&args.model_dir)
        .with_context(|| format!("creating {}", args.model_dir.display()))?;
    let revision = resolve_revision(&agent, &auth)?;
    println!("{REPO} at revision {revision}");
    for file in FILES {
        fetch(&agent, &auth, &revision, file, &args.model_dir)?;
    }
    fs::write(args.model_dir.join("REVISION"), format!("{revision}\n"))?;
    println!("done: {}", args.model_dir.display());
    Ok(())
}

/// Commit that `main` points to, so that all files come from one version.
fn resolve_revision(agent: &Agent, auth: &str) -> Result<String> {
    let mut resp = agent
        .get(format!("{HOST}/api/models/{REPO}/revision/main"))
        .header("Authorization", auth)
        .call()?;
    check_status(resp.status().as_u16())?;
    let info: serde_json::Value = serde_json::from_str(&resp.body_mut().read_to_string()?)?;
    let sha = info["sha"].as_str().context("no revision in API reply")?;
    ensure!(
        sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
        "unexpected revision format"
    );
    Ok(sha.to_owned())
}

/// The server refused the request. Asking again would give the same answer.
#[derive(Debug, thiserror::Error)]
enum Refused {
    #[error("401: Hugging Face did not accept HF_TOKEN")]
    BadToken,
    #[error("403: no access to {REPO} yet, or the token cannot read gated repos")]
    NoAccess,
    #[error("404: file not found in {REPO}")]
    NotFound,
}

fn check_status(status: u16) -> Result<()> {
    match status {
        200 | 206 => Ok(()),
        401 => Err(Refused::BadToken.into()),
        403 => Err(Refused::NoAccess.into()),
        404 => Err(Refused::NotFound.into()),
        s => bail!("unexpected HTTP status {s}"),
    }
}

fn fetch(agent: &Agent, auth: &str, revision: &str, file: &str, dir: &Path) -> Result<()> {
    let dest = dir.join(file);
    if dest.exists() {
        println!("{file}: already present");
        return Ok(());
    }
    // The revision is in the name so a partial file never mixes two versions.
    let part = dir.join(format!("{file}.{}.part", &revision[..12]));
    let url = format!("{HOST}/{REPO}/resolve/{revision}/{file}");
    let mut attempt = 1;
    loop {
        match fetch_once(agent, auth, &url, file, &part) {
            Ok(()) => break,
            Err(e) if attempt < MAX_ATTEMPTS && !e.is::<Refused>() => {
                eprintln!("\n{file}: attempt {attempt} stopped: {e:#}; resuming");
                attempt += 1;
                std::thread::sleep(Duration::from_secs(3));
            }
            Err(e) => return Err(e.context(format!("downloading {file}"))),
        }
    }
    fs::rename(&part, &dest)?;
    Ok(())
}

/// One request, continuing from the end of `part`. Ok only if the file is complete.
fn fetch_once(agent: &Agent, auth: &str, url: &str, file: &str, part: &Path) -> Result<()> {
    let have = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    let mut req = agent
        .get(url)
        .header("Authorization", auth)
        .header("Accept-Encoding", "identity");
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
    }
    let resp = req.call()?;
    let status = resp.status().as_u16();
    if status == 416 {
        // Nothing left to resume from: the partial file is unusable.
        fs::remove_file(part)?;
        bail!("server rejected the resume position; starting over");
    }
    check_status(status)?;

    let header = |name: &str| resp.headers().get(name).and_then(|v| v.to_str().ok());
    let (mut out, mut done, total) = if status == 206 {
        let range = header("content-range").context("no Content-Range")?;
        ensure!(
            range.starts_with(&format!("bytes {have}-")),
            "server resumed at the wrong position"
        );
        let total = range.rsplit('/').next().and_then(|t| t.parse::<u64>().ok());
        (OpenOptions::new().append(true).open(part)?, have, total)
    } else {
        let total = header("content-length").and_then(|t| t.parse::<u64>().ok());
        (File::create(part)?, 0, total)
    };
    let total = total.context("server did not report a size")?;

    let mut reader = resp.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut shown = u64::MAX;
    while done < total {
        let n = reader.read(&mut buf)?;
        ensure!(n > 0, "connection closed at {done} of {total} bytes");
        out.write_all(&buf[..n])?;
        done += n as u64;
        let pct = done * 100 / total;
        if pct != shown {
            shown = pct;
            print!("\r{file}: {pct}% of {:.1} MB", total as f64 / 1e6);
            std::io::stdout().flush()?;
        }
    }
    ensure!(done == total, "got {done} bytes, expected {total}");
    out.sync_all()?;
    println!();
    Ok(())
}
