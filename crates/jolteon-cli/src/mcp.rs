//! `jolteon-mcp` — `<800`-token 4-tool Model Context Protocol (JSON-RPC 2.0 over stdio) server
//! matching `forma-mcp` and `hullyeah-mcp` conventions: `eval`, `inspect`, `tx`, `export`.

use jolteon_cpu::loaders::{parse_json, JVal};
use jolteon_dsl::Session;
use std::fs;
use std::io::{self, BufRead, Write};

/// Compact 4-tool MCP schema strictly < 800 o200k tokens total.
const TOOLS_LIST_JSON: &str = r#"{"tools":[{"name":"eval","description":"Run Jolteon-Pipe v0.1 scene/lighting/render script (Z-up meters; strict rolls back failed 9-invariant oracle checks). Sources: import(path,as=), box/sphere/cyl/torus/plane, studio_cyclorama. Pipe(|): mat(name,base=,metallic=,rough=,aniso=,ior=,trans=,dispersion=,shader=,shader_file=,coat=,fuzz=,irid=,emission=), place/ground/move/rot/scale, shadow_catcher, hero. Lights/Env: env(studio_soft|studio_3point|product_dark_rim|arch_overcast|clear_day_sky|golden_hour_sky|sky,ev=,rot=), area_light/sun_light/point_light|aim(target,az=,el=,dist=), clear_lights. Cam/Render: camera(fov=,lens=,fstop=,focus=,shift=)|frame(hero,fill=,az=,el=), render(engine=realtime|fast|pt,res=,spp=,taa=,csm=,fxaa=,rt_scale=,sharpen=,tone=agx|agx_punchy|pbr_neutral|aces,denoise=atrous|fast|off,ev=,bloom=,ssr=,ssilvb=,transparent=,include_hulls=,lod=,strict=).","inputSchema":{"type":"object","properties":{"code":{"type":"string"},"script_path":{"type":"string","description":"Append this UTF-8 .jolt script after code in the same eval (e.g. lights.jolt)."},"from_checkpoint":{"type":"string","description":"For each animated still, start from saved rest, frame camera, then pose."},"load_path":{"type":"string","description":"Optional .glb/.obj/.stl/.usda/.blend to load first (auto-hides Hullyeah UCX_* hulls)."},"strict":{"type":"boolean","default":true}}}},{"name":"inspect","description":"Return ~95-token photometric & spatial summary (exposure, visibility, occluders, light shares, FPS, 9-invariant status) + optional (u,v) ray probe.","inputSchema":{"type":"object","properties":{"probe_u":{"type":"number"},"probe_v":{"type":"number"}}}},{"name":"tx","description":"O(1) CoW scene state control: checkpoint, rollback, undo, or reset.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["checkpoint","rollback","undo","reset"]},"tag":{"type":"string"}},"required":["action"]}},{"name":"export","description":"Export rendered .png, linear multi-AOV+Cryptomatte .exr, or 1-call contact sheet (turn6|4view).","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"sheet":{"type":"string","enum":["none","turn6","4view"],"default":"none"}},"required":["path"]}}]}"#;

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut session: Option<Session> = None;

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let Ok(req) = parse_json(trimmed) else { continue };
        let Some(id) = req.get("id") else { continue };
        let id_str = json_encode_id(id);
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        let resp = match method {
            "initialize" => format!(
                r#"{{"jsonrpc":"2.0","id":{id_str},"result":{{"protocolVersion":"2024-11-05","capabilities":{{"tools":{{}}}},"serverInfo":{{"name":"jolteon-mcp","version":"0.1.0"}}}}}}"#
            ),
            "ping" => format!(r#"{{"jsonrpc":"2.0","id":{id_str},"result":{{}}}}"#),
            "tools/list" => format!(r#"{{"jsonrpc":"2.0","id":{id_str},"result":{TOOLS_LIST_JSON}}}"#),
            "tools/call" => {
                let params = req.get("params");
                let name = params.and_then(|p| p.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                let args = params.and_then(|p| p.get("arguments"));
                let (text, is_err) = handle_tool(session.get_or_insert_with(Session::new), name, args);
                format!(
                    r#"{{"jsonrpc":"2.0","id":{id_str},"result":{{"content":[{{"type":"text","text":{}}}],"isError":{is_err}}}}}"#,
                    json_escape(&text)
                )
            }
            _ => format!(r#"{{"jsonrpc":"2.0","id":{id_str},"error":{{"code":-32601,"message":"method not found"}}}}"#),
        };
        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
}

fn handle_tool(session: &mut Session, name: &str, args: Option<&JVal>) -> (String, bool) {
    match name {
        "eval" => {
            let code = match args.and_then(|a| a.get("code")) {
                Some(JVal::Str(code)) => Some(code.as_str()),
                Some(_) => return ("code must be a string".into(), true),
                None => None,
            };
            let combined;
            let code = match args.and_then(|a| a.get("script_path")) {
                Some(JVal::Str(path)) => {
                    let file = match fs::read_to_string(path) {
                        Ok(text) => text,
                        Err(e) => return (format!("cannot read script_path '{path}': {e}"), true),
                    };
                    combined = match code {
                        Some(prefix) => format!("{prefix}\n{file}"),
                        None => file,
                    };
                    combined.as_str()
                }
                Some(_) => return ("script_path must be a file path".into(), true),
                None => match code {
                    Some(text) => text,
                    None => return ("supply code or script_path".into(), true),
                },
            };
            let strict = args.and_then(|a| a.get("strict")).and_then(|v| v.as_bool()).unwrap_or(true);
            let preload = args.and_then(|a| a.get("load_path")).and_then(|v| v.as_str()).map(|lp| {
                let path = std::path::Path::new(lp);
                (path.file_stem().and_then(|s| s.to_str()).unwrap_or("hero"), path)
            });
            let checkpoint = match args.and_then(|a| a.get("from_checkpoint")) {
                Some(JVal::Str(tag)) => Some(tag.as_str()),
                Some(_) => return ("from_checkpoint must be a checkpoint name".into(), true),
                None => None,
            };
            match session.eval_probe_transaction(checkpoint, code, strict, preload) {
                Ok(out) => (out.summary, false),
                Err(e) => (e, true),
            }
        }
        "inspect" => {
            let probe = match (
                args.and_then(|a| a.get("probe_u")).and_then(|v| v.as_f32()),
                args.and_then(|a| a.get("probe_v")).and_then(|v| v.as_f32()),
            ) {
                (Some(u), Some(v)) => Some((u, v)),
                _ => None,
            };
            (session.inspect(probe), false)
        }
        "tx" => {
            let action = args.and_then(|a| a.get("action")).and_then(|v| v.as_str()).unwrap_or("");
            let tag = args.and_then(|a| a.get("tag")).and_then(|v| v.as_str()).unwrap_or("default");
            match action {
                "checkpoint" => { session.checkpoint(tag); (format!("checkpoint '{tag}' saved"), false) }
                "rollback" => match session.rollback(tag) { Ok(()) => (format!("rolled back to '{tag}'"), false), Err(e) => (e, true) },
                "undo" => match session.undo() { Ok(()) => ("undid last op".into(), false), Err(e) => (e, true) },
                "reset" => { session.reset(); ("scene reset".into(), false) }
                _ => (format!("unknown tx action '{action}'"), true),
            }
        }
        "export" => {
            let Some(path) = args.and_then(|a| a.get("path")).and_then(|v| v.as_str()) else {
                return ("missing 'path'".into(), true);
            };
            let sheet = args.and_then(|a| a.get("sheet")).and_then(|v| v.as_str()).unwrap_or("none");
            let lower = path.to_ascii_lowercase();
            let res: Result<usize, String> = if lower.ends_with(".exr") {
                let b = session.export_exr();
                let n = b.len();
                fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
            } else if sheet != "none" {
                session.export_contact_sheet(sheet).and_then(|b| {
                    let n = b.len();
                    fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
                })
            } else {
                session.export_png_to_path(std::path::Path::new(path))
            };
            match res {
                Ok(n) => (format!("wrote {n} bytes to {path}"), false),
                Err(e) => (format!("export failed: {e}"), true),
            }
        }
        other => (format!("unknown tool '{other}'"), true),
    }
}

fn json_encode_id(v: &JVal) -> String {
    match v {
        JVal::Num(n) => format!("{}", *n as i64),
        JVal::Str(s) => json_escape(s),
        _ => "null".into(),
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::{handle_tool, parse_json, Session};

    #[test]
    fn file_and_inline_code_share_one_transaction() {
        let path = std::env::temp_dir().join(format!("lights-{}.jolt", std::process::id()));
        let encoded = super::json_escape(path.to_str().unwrap());
        let args = parse_json(&format!(
            r#"{{"code":"part = box(1,2,3)","script_path":{encoded},"strict":false}}"#
        )).unwrap();
        let mut session = Session::new();
        std::fs::write(&path, "part | move(0,1,0)\nenv(\"studio_3point\",ev=0.4)").unwrap();
        assert!(!handle_tool(&mut session, "eval", Some(&args)).1);
        let mut reference = Session::new();
        reference.eval_probe("part = box(1,2,3)\npart | move(0,1,0)\nenv(\"studio_3point\",ev=0.4)", false);
        assert_eq!(session.export_png(), reference.export_png());
        let count = session.scene.objects.len();
        std::fs::write(&path, "invalid_name").unwrap();
        assert!(handle_tool(&mut session, "eval", Some(&args)).1);
        std::fs::remove_file(&path).unwrap();
        assert!(handle_tool(&mut session, "eval", Some(&args)).1);
        assert_eq!(session.scene.objects.len(), count);
        assert_eq!(session.export_png(), reference.export_png());
        session.undo().unwrap();
        assert!(session.scene.objects.is_empty());
    }

    #[test]
    fn failed_import_and_retry_leave_one_instance_and_one_undo_step() {
        let path = std::env::temp_dir().join(format!("jolteon-retry-{}.obj", std::process::id()));
        std::fs::write(&path, b"o hinge\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let mut session = Session::new();
        let run = |session: &mut Session, code: &str, preload: bool, strict: bool| {
            let load = if preload {
                format!(r#","load_path":{}"#, super::json_escape(path.to_str().unwrap()))
            } else {
                String::new()
            };
            let args = parse_json(&format!(
                r#"{{"code":{},"strict":{strict}{load}}}"#, super::json_escape(code)
            )).unwrap();
            handle_tool(session, "eval", Some(&args))
        };
        assert!(!run(&mut session, "base = box(1,1,1)", false, false).1);
        let original = session.export_png();
        let objects = session.scene.objects.len();
        let import = format!("import({},as=\"hinge\")", super::json_escape(path.to_str().unwrap()));
        for (code, strict) in [
            (import.as_str(), false),
            ("unknown_name", false),
            ("render(ev=9)", true),
        ] {
            assert!(run(&mut session, code, true, strict).1, "{code}");
            assert_eq!(session.scene.objects.len(), objects);
            assert_eq!(session.export_png(), original);
        }
        assert!(!run(&mut session, &import, false, false).1);
        assert_eq!(session.scene.objects.len(), objects + 1);
        session.undo().unwrap();
        assert_eq!(session.export_png(), original);
        session.undo().unwrap();
        assert!(session.scene.objects.is_empty());
        assert!(session.undo().is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn checkpointed_still_is_repeatable_after_pose_change_and_failed_retry() {
        let mut session = Session::new();
        let call = |session: &mut Session, tool, json: &str| {
            let args = parse_json(json).expect("valid MCP arguments");
            handle_tool(session, tool, Some(&args))
        };
        let init = r#"{"code":"arm = box(1,0.3,0.2)\ncamera(fov=36) | frame(arm)\nrender(engine=\"fast\",res=(64,64))","strict":false}"#;
        let closed = r#"{"from_checkpoint":"rest","code":"camera(fov=36) | frame(arm,az=-40,el=25)\narm | rot(0,0,0)","strict":false}"#;
        let open = r#"{"from_checkpoint":"rest","code":"camera(fov=36) | frame(arm,az=32,el=25)\narm | rot(0,0,90) | move(1,0,0)","strict":false}"#;
        assert!(!call(&mut session, "eval", init).1);
        assert!(!call(&mut session, "tx", r#"{"action":"checkpoint","tag":"rest"}"#).1);
        assert!(!call(&mut session, "eval", closed).1);
        let closed_image = session.export_png();

        assert!(!call(&mut session, "eval", open).1);
        let open_image = session.export_png();
        assert_ne!(closed_image, open_image);
        for invalid in [
            r#"{"from_checkpoint":"missing","code":""}"#,
            r#"{"from_checkpoint":"rest","code":"arm | nonexistent()"}"#,
            r#"{"from_checkpoint":"rest","code":"render(ev=9)","strict":true}"#,
        ] {
            assert!(call(&mut session, "eval", invalid).1, "{invalid}");
            assert_eq!(session.export_png(), open_image);
        }
        assert!(!call(&mut session, "eval", closed).1);
        assert_eq!(session.export_png(), closed_image);
        session.undo().expect("undo the closed still");
        assert_eq!(session.export_png(), open_image);
    }
}
