//! Stdio worker for independent single-frame jobs. EOF releases the GPU device.
use super::{BackendPref, FrameRenderer};
use jolteon_dsl::Session;
use std::{
    fs,
    io::{self, BufRead, Write},
    path::Path,
    process::ExitCode,
};

pub(super) fn run(args: &[String]) -> ExitCode {
    let mut backend = BackendPref::default_for_build();
    let mut strict = true;
    let mut save_on_fail = false;
    let mut look = jolteon_cpu::look::Look::Default;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--backend" => match args
                .next()
                .ok_or_else(|| "missing backend".to_string())
                .and_then(|s| BackendPref::parse(s))
            {
                Ok(value) => backend = value,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            },
            "--strict" => strict = true,
            "--no-strict" => strict = false,
            "--save-on-fail" => save_on_fail = true,
            "--look" => match args
                .next()
                .ok_or_else(|| "missing look".to_string())
                .and_then(|s| jolteon_cpu::look::Look::parse(s))
            {
                Ok(value) => look = value,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            },
            _ => {
                eprintln!("unknown eval-worker option '{arg}'");
                return ExitCode::from(2);
            }
        }
    }

    let renderer = match FrameRenderer::open(backend) {
        Ok(renderer) => renderer,
        Err(e) => {
            eprintln!("ERR [worker]: {e}");
            return ExitCode::FAILURE;
        }
    };
    match serve(io::stdin().lock(), io::stdout().lock(), &renderer, strict, save_on_fail, look) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERR [worker]: {e}");
            ExitCode::FAILURE
        }
    }
}

fn serve(
    mut input: impl BufRead,
    mut output: impl Write,
    renderer: &FrameRenderer,
    strict: bool,
    save_on_fail: bool,
    look: jolteon_cpu::look::Look,
) -> io::Result<()> {
    output.write_all(b"READY\0")?;
    output.flush()?;
    while let Some(script) = read_path(&mut input)? {
        let out = read_path(&mut input)?
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "missing PNG path"))?;
        let result = (|| {
            let script = std::str::from_utf8(&script).map_err(|e| e.to_string())?;
            let out = std::str::from_utf8(&out).map_err(|e| e.to_string())?;
            eval_png(Path::new(script), Path::new(out), renderer, strict, save_on_fail, look)
        })();
        let (status, summary) = match result {
            Ok(s) => ("OK", s),
            Err(e) => ("ERR", e),
        };
        write!(output, "{status}\n{}\0", summary.replace('\0', "\\0"))?;
        output.flush()?;
    }
    Ok(())
}

fn read_path(input: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    let mut path = Vec::new();
    if input.read_until(0, &mut path)? == 0 {
        return Ok(None);
    }
    if path.pop() != Some(0) {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "unterminated path",
        ));
    }
    Ok(Some(path))
}

fn eval_png(
    script: &Path,
    out: &Path,
    renderer: &FrameRenderer,
    strict: bool,
    save_on_fail: bool,
    look: jolteon_cpu::look::Look,
) -> Result<String, String> {
    let code =
        fs::read_to_string(script).map_err(|e| format!("read '{}': {e}", script.display()))?;
    let mut session = Session::new();
    session.base_dir = script.parent().map(Path::to_owned);
    session.save_on_fail = save_on_fail;
    session.look = look;
    let result = match renderer {
        FrameRenderer::Cpu => session.eval_to_png_auto(&code, strict, out)?,
        #[cfg(feature = "gpu")]
        FrameRenderer::Gpu { .. } => {
            let result =
                session.try_eval_with(&code, strict, |scene, cfg, _| renderer.render(scene, cfg));
            if result.rendered {
                fs::write(out, session.export_png())
                    .map_err(|e| format!("write '{}': {e}", out.display()))?;
            }
            result
        }
    };
    // a kept strict FAIL (--save-on-fail) is reported as ERR with its summary; the PNG stays on disk
    if result.rendered && (result.ok || !strict) {
        Ok(result.summary)
    } else {
        Err(result.summary)
    }
}
