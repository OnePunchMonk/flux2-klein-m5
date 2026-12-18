use flux_engine_client::Client;
use serde_json::json;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let python = std::env::var("FLUX_ENGINE_PYTHON").unwrap_or_else(|_| "python3".into());
    let output = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "output.png".into());
    let model_path = std::env::var("FLUX_ENGINE_MODEL_PATH").ok();
    let mut client = Client::spawn(
        &python,
        64,
        if model_path.is_some() { None } else { Some(4) },
        model_path.as_deref(),
    )?;
    let response = client.request(&json!({"prompt":"A red ceramic fox on a wooden table, soft daylight","seed":42,"width":512,"height":512,"output":output}))?;
    println!("{response}");
    let status = client.shutdown()?;
    if !status.success() {
        return Err("worker exited unsuccessfully".into());
    }
    if response.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        return Err("generation failed".into());
    }
    Ok(())
}
