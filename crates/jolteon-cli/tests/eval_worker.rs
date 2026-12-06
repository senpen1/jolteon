use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

fn worker(input: &[u8]) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_jolteon"))
        .args(["eval-worker", "--backend", "cpu", "--no-strict"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

fn request(input: &mut Vec<u8>, script: &Path, output: &Path) {
    for path in [script, output] {
        input.extend_from_slice(path.to_str().unwrap().as_bytes());
        input.push(0);
    }
}

#[test]
fn jobs_are_independent_and_survive_a_failed_request() {
    let dir = std::env::temp_dir().join(format!("jolteon-worker-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("sphère one.jolt");
    let second = dir.join("empty.jolt");
    let second_png = dir.join("second.png");
    let standalone_png = dir.join("standalone.png");
    let config = "render(engine=\"realtime\",res=(32,32),taa=1,strict=false)";
    fs::write(&scene, format!("orb = sphere(1.0)\n{config}")).unwrap();
    fs::write(&second, config).unwrap();
    let mut requests = Vec::new();
    request(&mut requests, &scene, &dir.join("first.png"));
    request(
        &mut requests,
        &dir.join("absent.jolt"),
        &dir.join("absent.png"),
    );
    request(&mut requests, &second, &second_png);
    let response = worker(&requests);
    assert!(response.status.success(), "{:?}", response.stderr);
    let stdout = String::from_utf8(response.stdout).unwrap();
    let messages: Vec<_> = stdout.split_terminator('\0').collect();
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0], "READY");
    assert!(messages[1].starts_with("OK\n"), "{}", messages[1]);
    assert!(messages[2].starts_with("ERR\n"), "{}", messages[2]);
    assert!(messages[3].starts_with("OK\n"), "{}", messages[3]);
    assert!(!dir.join("absent.png").exists());
    let standalone = Command::new(env!("CARGO_BIN_EXE_jolteon"))
        .arg("eval")
        .arg(&second)
        .args(["--backend", "cpu", "--no-strict", "--out"])
        .arg(&standalone_png)
        .output()
        .unwrap();
    assert!(standalone.status.success(), "{:?}", standalone.stderr);
    assert_eq!(
        fs::read(second_png).unwrap(),
        fs::read(standalone_png).unwrap()
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn incomplete_requests_exit_with_an_error() {
    for record in [b"script\0".as_slice(), b"script\0unfinished"] {
        let response = worker(record);
        assert!(!response.status.success());
        assert_eq!(response.stdout, b"READY\0");
    }
}
