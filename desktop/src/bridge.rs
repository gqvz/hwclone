use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Clone, Debug, Deserialize)]
pub struct Info {
    pub key: String,
    pub title: String,
    pub writer: String,
    pub device: String,
    pub pages: usize,
    pub strokes: usize,
    pub tags: usize,
    pub approved: usize,
    pub verified: usize,
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub struct Tag {
    pub unit_type: String,
    pub identity: String,
    pub stroke_ids: Vec<u32>,
    pub attrs: BTreeMap<String, String>,
}

impl Tag {
    pub fn approved(&self) -> bool {
        self.attrs.get("review").is_some_and(|v| v == "approved")
    }
    pub fn set_approved(&mut self, yes: bool) {
        self.attrs.insert(
            "review".into(),
            if yes { "approved" } else { "pending" }.into(),
        );
    }
}

#[derive(Clone, Deserialize)]
pub struct Stroke {
    pub id: u32,
    pub points: Vec<[f32; 2]>,
}

#[derive(Deserialize)]
pub struct Page {
    pub info: Info,
    pub index: usize,
    pub note: String,
    pub tags: Vec<Tag>,
    pub strokes: Vec<Stroke>,
    pub text: String,
    pub verified: bool,
    pub diagram: bool,
}

pub fn workspace() -> PathBuf {
    std::env::var_os("HWCLONE_STUDIO")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share")
                })
                .join("hwclone")
        })
}

pub fn worker(request: Value) -> Result<Value> {
    run_in(request, &workspace())
}

fn run_in(request: Value, root: &Path) -> Result<Value> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let python = std::env::var_os("HWCLONE_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo.join(".venv/bin/python"));
    let mut child = Command::new(&python)
        .args(["-m", "hwclone.studio"])
        .env("HWCLONE_STUDIO", std::path::absolute(root)?)
        .current_dir(repo)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| {
            format!(
                "Cannot start {}. Run uv sync --extra saber.",
                python.display()
            )
        })?;
    serde_json::to_writer(child.stdin.take().unwrap(), &request)?;
    let out = child.wait_with_output()?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!(
            "{}",
            err.lines()
                .last()
                .unwrap_or("Studio worker exited unexpectedly")
        );
    }
    Ok(serde_json::from_slice(&out.stdout)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    #[ignore = "requires the optional native Saber demo note and Python environment"]
    fn native_saber_through_the_desktop_worker() -> Result<()> {
        let root = std::env::temp_dir().join(format!("hwclone-test-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        let mut lines = vec![""; 15];
        lines[10] = "Let d(x,y) = min journey length in mins";
        let response = run_in(
            json!({"action":"import","writer":"test",
            "path":"out/saber-demo-notes/Metric Spaces Week 1.sba",
            "text":json!({"1":lines}).to_string()}),
            &root,
        )?;
        let mut page: Page = serde_json::from_value(response)?;
        assert_eq!(page.strokes.len(), 454);
        assert_eq!(page.tags.len(), 12);
        assert_eq!(page.tags[0].stroke_ids, [312, 313, 314, 315]);
        for tag in &mut page.tags {
            tag.set_approved(true);
        }
        let response = run_in(
            json!({"action":"save","key":page.info.key,"text":page.text,
            "tags":page.tags,"verified":false}),
            &root,
        )?;
        assert_eq!(response["info"]["approved"], 12);
        let result = run_in(
            json!({"action":"render","text":"Let min journey length in mins","writer":"test"}),
            &root,
        )?;
        assert_eq!(result["recorded_words"], 6);
        let dir = Path::new(result["output"].as_str().unwrap());
        for file in [
            "document.pdf",
            "document.svg",
            "model/bank.npz",
            "preview.png",
        ] {
            assert!(dir.join(file).metadata()?.len() > 0);
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
