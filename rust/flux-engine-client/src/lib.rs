//! Sequential JSONL client for the Python `flux_engine` worker.
//! The worker executes MLX/mflux in Python; this is not a native MLX backend.
use serde_json::Value;
use std::io::{self, BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct Client {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl Client {
    /// Launch an installed `flux_engine` with the selected Python interpreter.
    /// Checkpoint access, MLX, and package dependencies must be configured there.
    pub fn spawn(
        python: &str,
        cache_mb: u32,
        quantize: Option<u8>,
        model_path: Option<&str>,
    ) -> io::Result<Self> {
        let mut command = Command::new(python);
        command.args(["-m", "flux_engine", "--cache-mb", &cache_mb.to_string()]);
        if let Some(bits) = quantize {
            command.args(["--quantize", &bits.to_string()]);
        }
        if let Some(path) = model_path {
            command.args(["--model-path", path]);
        }
        Self::spawn_command(&mut command)
    }

    fn spawn_command(command: &mut Command) -> io::Result<Self> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("worker stdin unavailable"))?;
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| io::Error::other("worker stdout unavailable"))?,
        );
        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout,
        })
    }

    /// Send one request and return the worker's JSON response, including `ok`.
    /// Calls are serialized by `&mut self`. The worker may take minutes to load.
    pub fn request(&mut self, request: &Value) -> io::Result<Value> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "worker stdin closed"))?;
        serde_json::to_writer(&mut *stdin, request)?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        let mut line = String::new();
        if self.stdout.read_line(&mut line)? == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "worker exited before responding",
            ));
        }
        serde_json::from_str(&line).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
    /// Close worker stdin and wait for normal cleanup. Call only while no request is running.
    pub fn shutdown(mut self) -> io::Result<std::process::ExitStatus> {
        self.stdin.take();
        self.child.wait()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn sends_multiple_requests_and_preserves_worker_errors() {
        let mut cmd = Command::new("/usr/bin/python3");
        cmd.args(["-u", "-c", "import json,sys\nfor line in sys.stdin:\n x=json.loads(line); print(json.dumps({'ok':x.get('ok',False),'echo':x.get('value')}),flush=True)"]);
        let mut client = Client::spawn_command(&mut cmd).unwrap();
        assert_eq!(
            client.request(&json!({"ok":true,"value":42})).unwrap(),
            json!({"ok":true,"echo":42})
        );
        assert_eq!(
            client.request(&json!({"ok":false})).unwrap(),
            json!({"ok":false,"echo":null})
        );
    }
    #[test]
    fn reports_eof_from_dead_worker() {
        let mut cmd = Command::new("/usr/bin/python3");
        cmd.args(["-c", "import sys; sys.stdin.readline()"]);
        let mut client = Client::spawn_command(&mut cmd).unwrap();
        assert_eq!(
            client.request(&json!({})).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }
}
