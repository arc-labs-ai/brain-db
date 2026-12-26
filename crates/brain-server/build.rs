use std::path::Path;
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    Some(text.trim().to_owned())
}

fn repository_commit() -> Option<String> {
    let root = git(&["rev-parse", "--show-toplevel"])?;
    if !Path::new(&root)
        .join("crates/brain-server/Cargo.toml")
        .is_file()
    {
        return None;
    }
    let head_ref = git(&["symbolic-ref", "-q", "HEAD"]);
    for name in ["HEAD", "packed-refs", "index"]
        .into_iter()
        .chain(head_ref.as_deref())
    {
        if let Some(path) =
            git(&["rev-parse", "--git-path", name]).filter(|path| Path::new(path).is_file())
        {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    // The dirty mark reads every tracked file: the workspace sources and manifests.
    println!("cargo:rerun-if-changed={root}/crates");
    println!("cargo:rerun-if-changed={root}/Cargo.toml");
    println!("cargo:rerun-if-changed={root}/Cargo.lock");
    let mut commit = git(&["rev-parse", "--short=8", "HEAD"])?;
    let status = git(&[
        "--no-optional-locks",
        "status",
        "--porcelain",
        "--untracked-files=no",
    ])?;
    if !status.is_empty() {
        commit.push_str("-dirty");
    }
    Some(commit)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=GIT_COMMIT");
    let commit = std::env::var("GIT_COMMIT")
        .ok()
        .filter(|value| !value.trim().is_empty() && !value.chars().any(char::is_control))
        .or_else(repository_commit);
    println!(
        "cargo:rustc-env=BRAIN_BUILD_COMMIT={}",
        commit.as_deref().unwrap_or("unknown")
    );
}
