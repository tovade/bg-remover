//! The command-line tool, end to end on a golden image (fp32 model on the CPU).

use std::process::Command;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

fn cli() -> Option<Command> {
    let model = format!("{ROOT}/models/logo_matting.onnx");
    if !std::path::Path::new(&model).is_file() {
        eprintln!("skipped: {model} not found (export it with ml/scripts/export_onnx.py)");
        return None;
    }
    let mut c = Command::new(env!("CARGO_BIN_EXE_logo-bg-cli"));
    c.env("LOGO_MODEL_PATH", model).arg("--cpu");
    Some(c)
}

#[test]
fn saves_png_and_svg_and_skips_its_own_output() {
    let Some(_) = cli() else { return };
    let dir = std::env::temp_dir().join(format!("logo-bg-cli-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(format!("{ROOT}/models/golden/flat.png"), dir.join("flat.png")).unwrap();

    let run = |args: &[&str]| cli().unwrap().arg(&dir).args(args).output().unwrap();
    let out = run(&[]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let png = image::open(dir.join("flat-transparent.png")).unwrap().to_rgba8();
    assert!(png.pixels().any(|p| p[3] == 0) && png.pixels().any(|p| p[3] == 255));

    // Second run on the folder: the earlier result is not processed again.
    let out = run(&["-f", "svg", "-q"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(std::fs::read_to_string(dir.join("flat-transparent.svg")).unwrap().contains("<path"));
    assert!(!dir.join("flat-transparent-transparent.svg").exists());

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bad_input_fails_with_a_message() {
    let Some(mut c) = cli() else { return };
    let out = c.arg("does-not-exist.png").output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("does not exist"));
}
