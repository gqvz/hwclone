use anyhow::{Context, Result, bail};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    sync::Mutex,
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

pub fn remote() -> Option<String> {
    std::env::var("HWCLONE_SSH").ok().filter(|s| !s.is_empty())
}

struct Worker {
    child: Child,
    output: BufReader<ChildStdout>,
    root: PathBuf,
    remote: bool,
}

impl Worker {
    fn start(root: &Path, host: Option<&str>) -> Result<Self> {
        let root = std::path::absolute(root)?;
        let mut cmd = if let Some(host) = host {
            let mut c = Command::new("ssh");
            c.args([
                "-T",
                "-oBatchMode=yes",
                "-oConnectTimeout=10",
                "-oServerAliveInterval=15",
                "-oForwardAgent=no",
                "--",
                host,
                if cfg!(test) {
                    "HWCLONE_SCRATCH=1 sh hwclone-gpu/worker.sh"
                } else {
                    "sh hwclone-gpu/worker.sh"
                },
            ]);
            c
        } else {
            let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
            let python = std::env::var_os("HWCLONE_PYTHON")
                .map(PathBuf::from)
                .unwrap_or_else(|| repo.join(".venv/bin/python"));
            let mut c = Command::new(python);
            c.args(["-m", "hwclone.studio", "--stream"])
                .env("HWCLONE_STUDIO", &root)
                .current_dir(repo);
            c
        };
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("Cannot start Studio worker")?;
        let output = BufReader::new(child.stdout.take().unwrap());
        Ok(Self {
            child,
            output,
            root,
            remote: host.is_some(),
        })
    }

    fn send(&mut self, mut request: Value) -> Result<Value> {
        if self.remote && request["action"] == "import" {
            let path = Path::new(request["path"].as_str().context("Missing Saber path")?);
            if path.metadata()?.len() > 64 * 1024 * 1024 {
                bail!("Saber note exceeds the 64 MiB transfer limit")
            }
            let name = path
                .file_name()
                .context("Missing filename")?
                .to_string_lossy()
                .into_owned();
            request["archive"] = Value::String(STANDARD.encode(std::fs::read(path)?));
            request["path"] = Value::String(name);
        }
        let input = self.child.stdin.as_mut().unwrap();
        serde_json::to_writer(&mut *input, &request)?;
        input.write_all(b"\n")?;
        input.flush()?;
        let mut line = String::new();
        if self.output.read_line(&mut line)? == 0 {
            bail!("Studio worker disconnected. Check SSH or Python setup and retry.")
        }
        let mut reply: Value = serde_json::from_str(&line)?;
        if self.remote && reply.get("files").is_some() {
            let id = reply["run"].as_str().context("Missing run ID")?;
            if id.is_empty() || !id.bytes().all(|c| c.is_ascii_hexdigit() || c == b'-') {
                bail!("Invalid run ID")
            }
            let dir = self.root.join("output").join(id);
            std::fs::create_dir_all(dir.parent().unwrap())?;
            std::fs::create_dir(&dir)?;
            let files = reply["files"].take();
            for (name, data) in files.as_object().context("Invalid output files")? {
                if !matches!(name.as_str(), "preview.png" | "source.md" | "document.pdf")
                    && !(name.starts_with("document")
                        && name.ends_with(".svg")
                        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.'))
                {
                    bail!("Unexpected output filename")
                }
                std::fs::write(
                    dir.join(name),
                    STANDARD.decode(data.as_str().context("Missing file")?)?,
                )?;
            }
            reply["output"] = serde_json::to_value(dir)?;
        }
        Ok(reply)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.child.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn worker(request: Value) -> Result<Value> {
    static WORKER: Mutex<Option<Worker>> = Mutex::new(None);
    let mut slot = WORKER
        .lock()
        .map_err(|_| anyhow::anyhow!("Worker unavailable"))?;
    if slot.is_none() {
        *slot = Some(Worker::start(&workspace(), remote().as_deref())?);
    }
    let result = slot.as_mut().unwrap().send(request);
    // Never replay a capture or a save after a transport failure.
    if result.is_err() {
        *slot = None;
    }
    let reply = result?;
    if let Some(message) = reply["error"].as_str() {
        bail!("{message}")
    }
    Ok(reply)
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
        let host = std::env::var("HWCLONE_TEST_SSH").ok();
        let mut worker = Worker::start(&root, host.as_deref())?;
        let note = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("out/saber-demo-notes/Metric Spaces Week 1.sba");
        let mut lines = vec![""; 15];
        lines[10] = "Let d(x,y) = min journey length in mins";
        let response = worker.send(json!({"action":"import","writer":"test",
            "path":note,
            "text":json!({"1":lines}).to_string()}))?;
        let mut page: Page = serde_json::from_value(response)?;
        assert_eq!(page.strokes.len(), 454);
        assert_eq!(page.tags.len(), 12);
        assert_eq!(page.tags[0].stroke_ids, [312, 313, 314, 315]);
        for tag in &mut page.tags {
            tag.set_approved(true);
        }
        let response = worker.send(json!({"action":"save","key":page.info.key,"text":page.text,
            "tags":page.tags,"verified":false}))?;
        assert_eq!(response["info"]["approved"], 12);
        let render =
            json!({"action":"render","text":"Let min journey length in mins","writer":"test"});
        let result = worker.send(render.clone())?;
        assert_eq!(result["recorded_words"], 6);
        assert_eq!(result["cache_hit"], false);
        assert_eq!(worker.send(render)?["cache_hit"], true);
        let dir = Path::new(result["output"].as_str().unwrap());
        for file in ["document.pdf", "document.svg", "source.md", "preview.png"] {
            assert!(dir.join(file).metadata()?.len() > 0);
        }
        assert_eq!(dir.join("model/bank.npz").exists(), host.is_none());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
