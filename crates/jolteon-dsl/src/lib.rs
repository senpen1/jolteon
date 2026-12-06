//! `jolteon-dsl` — Declarative `Jolteon-Pipe` scene/lighting/render DSL, GBNF grammar, and
//! transactional `Session` with O(1) CoW checkpoints & auto-rollback on `--strict` failure.

use jolteon_ir::shader;

use jolteon_bvh::SceneBvh;
use jolteon_cpu::encode::{encode_openexr, encode_png_rgba};
use jolteon_cpu::fixtures::{
    make_box, make_cylinder, make_plane, make_sphere, make_studio_cyclorama, make_torus,
};
use jolteon_cpu::loaders::load_scene_bytes;
#[cfg(not(target_arch = "wasm32"))]
use jolteon_cpu::loaders::load_scene_path;
use jolteon_cpu::oracle::probe_pixel;
use jolteon_cpu::realtime::TemporalHistory;
use jolteon_cpu::{render_contact_sheet, RenderOutput};
use jolteon_ir::{
    kelvin_to_rgb, DenoiseMode, EnvPreset, Light, LightKind, Mat4, Material, OpenPbrParams,
    RenderConfig, RenderEngineKind, Scene, SceneObject, ToneMapper, Vec3, PI,
};
use std::collections::BTreeMap;

/// Compact ~340-token language specification (`jolteon spec`).
pub fn spec_text() -> &'static str {
    r#"Jolteon-Pipe v0.1 (Z-up meters; solo or paired with forma/hullyeah .glb/.usda/.obj/.stl/.blend)
Sources:
  import("path.glb|obj|stl|usda|blend", as="hero")
  box(sx, sy, sz, z0=) | sphere(r, z0=) | cyl(r, h, z0=) | torus(R, r, z0=) | plane(size)
  studio_cyclorama(size=20, color=(0.14,0.15,0.17), rough=0.85)
Object Pipe (|):
  mat("preset_or_name", from="existing_material", base=(r,g,b), metallic=, rough=, aniso=, ior=, trans=, dispersion=, shader="..." or shader_file="path.surface", coat=, coat_rough=, fuzz=, irid=, emission=)
  Surface shaders: assignments to base, rough, metallic, coat, ior, dispersion, trans_color, emission; inputs pos, normal, uv. Example: grain=noise(pos*6); rough=0.1+0.5*grain
  place(x=, y=, z=) | ground(z=0) | move(x,y,z) | rot(rx,ry,rz) | scale(s)
  shadow_catcher(true|false) | hero(true|false)
Lighting & Environment:
  env("studio_soft"|"studio_3point"|"product_dark_rim"|"arch_overcast"|"clear_day_sky"|"golden_hour_sky"|"sky", ev=0, rot=0, sun_el=42, sun_az=35)
  area_light("key", size=(2.5,1.5), ev=4.2, power=, temp=5600, color=(r,g,b), pos=(x,y,z)) | aim(target, az=38, el=42, dist=5)
  sun_light("sun", az=35, el=42, power=5.0, temp=5800, angle=0.53)
  point_light("fill", pos=(x,y,z), power=100, temp=6500, radius=0.1)
  clear_lights()
Camera & Render:
  camera(fov=45, lens=, fstop=0, focus=, shift=(sx,sy), pos=(x,y,z), target=(x,y,z)) | frame(hero, fill=0.72, az=32, el=22)
  render(engine="realtime"|"fast"|"pt", res=(512,512), spp=16, taa=1, csm=3, fxaa=true, rt_scale=1.0, sharpen=0.35, tone="agx"|"agx_punchy"|"pbr_neutral"|"aces"|"standard", denoise="atrous"|"fast"|"off", ev=0, auto_ev=false, bloom=0.03, ssr=true, ssilvb=true, transparent=false, include_hulls=false, lod=0, seed=42, strict=true)"#
}

/// GBNF grammar for constrained decoding (`jolteon spec --gbnf`).
pub fn gbnf_grammar() -> &'static str {
    r#"root ::= (stmt "\n")*
stmt ::= (ident ws "=" ws)? expr (ws "|" ws call)*
expr ::= call (ws "+" ws call)*
call ::= ident "(" ws arglist? ws ")"
arglist ::= arg (ws "," ws arg)*
arg ::= (ident ws "=" ws)? value
value ::= string | tuple | number | bool | ident
tuple ::= "(" ws number (ws "," ws number)* ws ")"
bool ::= "true" | "false"
string ::= "\"" [^"\n]* "\""
number ::= "-"? [0-9]+ ("." [0-9]+)?
ident ::= [a-zA-Z_][a-zA-Z0-9_]*
ws ::= [ \t]*"#
}

#[derive(Clone, Debug)]
struct SessionSnapshot {
    scene: Scene,
    config: RenderConfig,
    vars: BTreeMap<String, Vec<usize>>,
}

#[derive(Clone, Debug)]
pub struct EvalResult {
    pub ok: bool,
    pub summary: String,
    pub rendered: bool,
}

#[derive(Clone, Debug)]
pub struct Session {
    pub scene: Scene,
    pub config: RenderConfig,
    pub vars: BTreeMap<String, Vec<usize>>,
    pub last_render: Option<RenderOutput>,
    pub last_probe_summary: Option<String>,
    pub temporal: TemporalHistory,
    cached_bvh: Option<(u64, std::sync::Arc<SceneBvh>)>,
    cached_env: Option<(u64, std::sync::Arc<jolteon_cpu::env::BakedEnv>)>,
    history: Vec<SessionSnapshot>,
    checkpoints: BTreeMap<String, SessionSnapshot>,
    #[cfg(not(target_arch = "wasm32"))]
    pub base_dir: Option<std::path::PathBuf>,
    /// Keep the frame of a strict-oracle FAIL (PNG written, `rendered = true`, `ok = false`) instead of
    /// discarding it. The scene state is still rolled back. CLI: `--save-on-fail`.
    pub save_on_fail: bool,
    /// Display look applied to every PNG this session writes (`Look::Default` = unchanged). CLI: `--look`.
    pub look: jolteon_cpu::look::Look,
}

fn scene_geom_fingerprint(scene: &Scene, cfg: &RenderConfig) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    };
    mix(&mut h, cfg.include_collision_hulls as u64);
    mix(&mut h, cfg.lod_level as u64);
    mix(&mut h, scene.meshes.len() as u64);
    mix(&mut h, scene.objects.len() as u64);
    for m in &scene.meshes {
        mix(&mut h, std::sync::Arc::as_ptr(m) as usize as u64);
        mix(&mut h, m.indices.len() as u64);
    }
    for o in &scene.objects {
        mix(&mut h, o.mesh_idx as u64);
        mix(&mut h, o.visible as u64);
        mix(&mut h, o.is_collision_hull as u64);
        mix(&mut h, o.is_shadow_catcher as u64);
        mix(&mut h, o.lod_level as u64);
        mix(&mut h, o.material_override.unwrap_or(u32::MAX) as u64);
        for &f in &o.transform.cols[0] { mix(&mut h, f.to_bits() as u64); }
        for &f in &o.transform.cols[1] { mix(&mut h, f.to_bits() as u64); }
        for &f in &o.transform.cols[2] { mix(&mut h, f.to_bits() as u64); }
        for &f in &o.transform.cols[3] { mix(&mut h, f.to_bits() as u64); }
    }
    h
}

fn scene_env_fingerprint(scene: &Scene) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    };
    mix(&mut h, scene.env.exposure_ev.to_bits() as u64);
    mix(&mut h, scene.env.rotation_deg.to_bits() as u64);
    match &scene.env.preset {
        EnvPreset::StudioSoft => mix(&mut h, 1),
        EnvPreset::Studio3Point => mix(&mut h, 2),
        EnvPreset::ProductDarkRim => mix(&mut h, 3),
        EnvPreset::ArchOvercast => mix(&mut h, 4),
        EnvPreset::ClearDaySky => mix(&mut h, 5),
        EnvPreset::GoldenHourSky => mix(&mut h, 6),
        EnvPreset::Solid(c) => {
            mix(&mut h, 7);
            mix(&mut h, c.x.to_bits() as u64);
            mix(&mut h, c.y.to_bits() as u64);
            mix(&mut h, c.z.to_bits() as u64);
        }
        EnvPreset::PhysicalSky { sun_elevation_deg, sun_azimuth_deg, air_density, dust_density, ozone_density, altitude_m } => {
            mix(&mut h, 8);
            for f in [*sun_elevation_deg, *sun_azimuth_deg, *air_density, *dust_density, *ozone_density, *altitude_m] {
                mix(&mut h, f.to_bits() as u64);
            }
        }
        EnvPreset::Hdri(t) => {
            mix(&mut h, 9);
            mix(&mut h, std::sync::Arc::as_ptr(&t.rgba8) as usize as u64);
            mix(&mut h, std::sync::Arc::as_ptr(&t.rgba32f) as usize as u64);
        }
    }
    h
}

impl Default for Session {
    fn default() -> Self { Self::new() }
}

impl Session {
    pub fn new() -> Self {
        Self {
            scene: Scene::default(),
            config: RenderConfig::default(),
            vars: BTreeMap::new(),
            last_render: None,
            last_probe_summary: None,
            temporal: TemporalHistory::new(),
            cached_bvh: None,
            cached_env: None,
            history: Vec::new(),
            checkpoints: BTreeMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            base_dir: None,
            save_on_fail: false,
            look: jolteon_cpu::look::Look::Default,
        }
    }

    /// PNG of a finished render with the session look applied (no copy when the look is `Default`).
    pub fn encode_png_with_look(&self, out: &RenderOutput) -> Vec<u8> {
        if self.look == jolteon_cpu::look::Look::Default {
            return encode_png_rgba(self.config.width, self.config.height, &out.rgba8);
        }
        let mut px = out.rgba8.clone();
        let t = std::time::Instant::now();
        let mode = jolteon_cpu::look::apply_look(&mut px, self.config.width, self.config.height, Some(&out.buffers), self.look);
        eprintln!("LOOK {:?}: {mode} {:.2} ms", self.look, t.elapsed().as_secs_f64() * 1000.0);
        encode_png_rgba(self.config.width, self.config.height, &px)
    }

    /// Return a cached `SceneBvh`, rebuilding only when geometry/transforms/LOD change.
    pub fn get_or_build_bvh(&mut self) -> std::sync::Arc<SceneBvh> {
        let key = scene_geom_fingerprint(&self.scene, &self.config);
        if let Some((k, ref b)) = self.cached_bvh {
            if k == key {
                return std::sync::Arc::clone(b);
            }
        }
        let b = std::sync::Arc::new(SceneBvh::build(
            &self.scene,
            self.config.include_collision_hulls,
            self.config.lod_level,
        ));
        self.cached_bvh = Some((key, std::sync::Arc::clone(&b)));
        b
    }

    /// Return a cached `BakedEnv`, rebuilding only when environment settings change.
    pub fn get_or_build_env(&mut self) -> std::sync::Arc<jolteon_cpu::env::BakedEnv> {
        let key = scene_env_fingerprint(&self.scene);
        if let Some((k, ref e)) = self.cached_env {
            if k == key {
                return std::sync::Arc::clone(e);
            }
        }
        let e = std::sync::Arc::new(jolteon_cpu::env::BakedEnv::build(&self.scene.env));
        self.cached_env = Some((key, std::sync::Arc::clone(&e)));
        e
    }

    fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot { scene: self.scene.clone(), config: self.config, vars: self.vars.clone() }
    }

    fn restore(&mut self, snap: SessionSnapshot) {
        self.scene = snap.scene;
        self.config = snap.config;
        self.vars = snap.vars;
    }

    pub fn checkpoint(&mut self, tag: &str) {
        self.checkpoints.insert(tag.to_string(), self.snapshot());
    }

    pub fn rollback(&mut self, tag: &str) -> Result<(), String> {
        let Some(snap) = self.checkpoints.get(tag).cloned() else {
            return Err(format!("unknown checkpoint '{tag}'"));
        };
        self.restore(snap);
        self.last_render = None;
        self.last_probe_summary = None;
        self.temporal.reset();
        Ok(())
    }

    pub fn undo(&mut self) -> Result<(), String> {
        let Some(snap) = self.history.pop() else { return Err("nothing to undo".into()); };
        self.restore(snap);
        self.last_render = None;
        self.last_probe_summary = None;
        self.temporal.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.scene = Scene::default();
        self.config = RenderConfig::default();
        self.vars.clear();
        self.last_render = None;
        self.last_probe_summary = None;
        self.cached_bvh = None;
        self.cached_env = None;
        self.temporal.reset();
        self.history.clear();
        self.checkpoints.clear();
    }

    /// Load raw bytes (`.glb`, `.gltf`, `.obj`, `.stl`, `.usda`, `.blend`) directly into the session (works in WASM too!).
    pub fn load_bytes(&mut self, alias: &str, ext: &str, bytes: &[u8]) -> Result<String, String> {
        let previous = self.snapshot();
        let objs = load_scene_bytes(&mut self.scene, bytes, ext, alias)?;
        self.history.push(previous);
        self.vars.insert(alias.to_string(), objs.clone());
        let b = self.scene.hero_bounds(self.config.include_collision_hulls, self.config.lod_level);
        if b.is_valid() && !self.scene.camera_from_asset {
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            self.scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, aspect);
        }
        let vis_cnt = objs.iter().filter(|&&i| !self.scene.objects[i].is_collision_hull && self.scene.objects[i].lod_level == 0).count();
        let hull_cnt = objs.iter().filter(|&&i| self.scene.objects[i].is_collision_hull).count();
        Ok(format!("loaded '{alias}' (.{ext}): {vis_cnt} visual objs, {hull_cnt} collision hulls (auto-hidden)"))
    }

    /// Load a scene from a filesystem path (supports external `.gltf` `.bin`/`.jpg`/`.png` resources!).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_path(&mut self, alias: &str, path: &std::path::Path) -> Result<String, String> {
        let previous = self.snapshot();
        let objs = load_scene_path(&mut self.scene, path, alias)?;
        self.history.push(previous);
        self.vars.insert(alias.to_string(), objs.clone());
        let b = self.scene.hero_bounds(self.config.include_collision_hulls, self.config.lod_level);
        if b.is_valid() && !self.scene.camera_from_asset {
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            self.scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, aspect);
        }
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("glb");
        let vis_cnt = objs.iter().filter(|&&i| !self.scene.objects[i].is_collision_hull && self.scene.objects[i].lod_level == 0).count();
        let hull_cnt = objs.iter().filter(|&&i| self.scene.objects[i].is_collision_hull).count();
        Ok(format!("loaded '{alias}' (.{ext}): {vis_cnt} visual objs, {hull_cnt} collision hulls (auto-hidden)"))
    }

    /// Evaluate a `Jolteon-Pipe` script; if `strict` is true and render/strict fails, rolls back atomically.
    /// Reuses cached `SceneBvh` and `BakedEnv` across camera/lighting/material edits (0 ms rebuild).
    pub fn eval(&mut self, code: &str, strict: bool) -> EvalResult {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        self.config.strict = strict;

        let statements = merge_multiline_statements(code);
        let mut did_render = false;
        for stmt in &statements {
            if let Err(e) = self.exec_stmt(stmt, &mut did_render, None) {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false };
            }
        }

        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        let out = jolteon_cpu::render_scene_with_cache(&self.scene, &bvh, &env, &self.config, &mut self.temporal);
        let ok = out.audit.strict_pass;
        let summary = out.summary.clone();
        if !ok && strict {
            self.restore(prev);
            self.history.pop();
            if self.save_on_fail {
                self.last_render = Some(out);
                self.last_probe_summary = None;
                return EvalResult { ok: false, summary, rendered: true };
            }
            return EvalResult { ok: false, summary, rendered: false };
        }
        self.last_render = Some(out);
        self.last_probe_summary = None;
        EvalResult { ok, summary, rendered: true }
    }

    /// Move 37 Lazy Probe-First Evaluation (~1-2 ms, zero dense framebuffer!):
    /// Runs `oracle::probe_audit()` over the cached BVH + IBL to validate all 9 `--strict` invariants
    /// and compute closed-form `hint: ev`/`fill` diagnostics. Rolls back atomically on strict failure,
    /// and leaves pixel materialization lazy until `export_png()` / `export_exr()` is called.
    pub fn eval_probe(&mut self, code: &str, strict: bool) -> EvalResult {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        match self.probe_script(code, strict, None) {
            Ok(out) => out,
            Err(summary) => {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                EvalResult { ok: false, summary, rendered: false }
            }
        }
    }

    /// Evaluate an independent still from a named checkpoint, with one undo step.
    /// The script frames the resting scene before applying its sampled transforms.
    ///
    /// # Errors
    /// An unknown checkpoint, failed import, script error or failed strict audit
    /// preserves the previously active scene and its exportable image.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_probe_from_checkpoint(
        &mut self,
        tag: &str,
        code: &str,
        strict: bool,
        preload: Option<(&str, &std::path::Path)>,
    ) -> Result<EvalResult, String> {
        self.eval_probe_transaction(Some(tag), code, strict, preload)
    }

    /// Apply the optional preload and all script statements as one undoable MCP eval.
    /// A non-strict audit may commit. Import and script errors always roll back.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_probe_transaction(
        &mut self,
        checkpoint: Option<&str>,
        code: &str,
        strict: bool,
        preload: Option<(&str, &std::path::Path)>,
    ) -> Result<EvalResult, String> {
        let previous = self.snapshot();
        let depth = self.history.len();
        if let Some(tag) = checkpoint {
            let rest = self.checkpoints.get(tag).cloned()
                .ok_or_else(|| format!("unknown checkpoint '{tag}'"))?;
            self.restore(rest);
        }
        let result = (|| {
            if let Some((alias, path)) = preload {
                self.load_path(alias, path).map_err(|e| format!("load_path failed: {e}"))?;
            }
            self.probe_script(code, strict, preload.map(|(_, path)| path))
        })();
        self.history.truncate(depth);
        if result.is_ok() {
            self.history.push(previous);
            if checkpoint.is_some() { self.temporal.reset(); }
        } else {
            self.restore(previous);
        }
        result
    }

    fn probe_script(&mut self, code: &str, strict: bool, preload: Option<&std::path::Path>) -> Result<EvalResult, String> {
        self.config.strict = strict;
        let mut did_render = false;
        for stmt in merge_multiline_statements(code) {
            self.exec_stmt(&stmt, &mut did_render, preload).map_err(|e| format!("ERR [dsl] {e}"))?;
        }

        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        let audit = jolteon_cpu::oracle::probe_audit(&self.scene, &bvh, &env, &self.config);
        let ok = audit.strict_pass;
        let summary = audit.format_summary(&self.scene, &self.config);
        if !ok && strict {
            return Err(summary);
        }
        self.last_render = None;
        self.last_probe_summary = Some(summary.clone());
        Ok(EvalResult { ok, summary, rendered: false })
    }

    /// Evaluate a `Jolteon-Pipe` script and write PNG directly to `out_path`.
    /// Automatically uses the constant-memory (`<32 MB`) streaming tiled PNG renderer for >2MP frames (e.g. 4K),
    /// and the full-buffer cached renderer for <=2MP frames.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_to_png_auto(&mut self, code: &str, strict: bool, out_path: &std::path::Path) -> Result<EvalResult, String> {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        self.config.strict = strict;

        let statements = merge_multiline_statements(code);
        let mut did_render = false;
        for stmt in &statements {
            if let Err(e) = self.exec_stmt(stmt, &mut did_render, None) {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return Ok(EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false });
            }
        }

        let px = self.config.width as u64 * self.config.height as u64;
        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        if px > 2_000_000 && self.look == jolteon_cpu::look::Look::Default {
            let f = std::fs::File::create(out_path)
                .map_err(|e| format!("create '{}': {e}", out_path.display()))?;
            let writer = std::io::BufWriter::with_capacity(65_536, f);
            let (audit, summary) = jolteon_cpu::render_scene_streaming_png(
                &self.scene, &bvh, &env, &self.config, writer,
            )?;
            let ok = audit.strict_pass;
            if !ok && strict {
                if !self.save_on_fail {
                    let _ = std::fs::remove_file(out_path);
                }
                self.restore(prev);
                self.history.pop();
                return Ok(EvalResult { ok: false, summary, rendered: self.save_on_fail });
            }
            self.last_render = None;
            self.last_probe_summary = Some(summary.clone());
            Ok(EvalResult { ok, summary, rendered: true })
        } else {
            let out = jolteon_cpu::render_scene_with_cache(
                &self.scene, &bvh, &env, &self.config, &mut self.temporal,
            );
            let ok = out.audit.strict_pass;
            let summary = out.summary.clone();
            if !ok && strict {
                self.restore(prev);
                self.history.pop();
                if self.save_on_fail {
                    let png = self.encode_png_with_look(&out);
                    std::fs::write(out_path, png)
                        .map_err(|e| format!("write '{}': {e}", out_path.display()))?;
                    self.last_render = Some(out);
                    self.last_probe_summary = None;
                    return Ok(EvalResult { ok: false, summary, rendered: true });
                }
                return Ok(EvalResult { ok: false, summary, rendered: false });
            }
            let png = self.encode_png_with_look(&out);
            std::fs::write(out_path, png)
                .map_err(|e| format!("write '{}': {e}", out_path.display()))?;
            self.last_render = Some(out);
            self.last_probe_summary = None;
            Ok(EvalResult { ok, summary, rendered: true })
        }
    }

    /// Evaluate a `Jolteon-Pipe` script using a custom render backend (e.g. Tier 2 Metal GPU).
    pub fn eval_with<F>(&mut self, code: &str, strict: bool, render_fn: F) -> EvalResult
    where
        F: FnOnce(&Scene, &RenderConfig, &mut TemporalHistory) -> RenderOutput,
    {
        self.try_eval_with(code, strict, |scene, cfg, history| Ok(render_fn(scene, cfg, history)))
    }

    /// Evaluate with a fallible renderer. A backend error participates in strict rollback.
    pub fn try_eval_with<F>(&mut self, code: &str, strict: bool, render_fn: F) -> EvalResult
    where
        F: FnOnce(&Scene, &RenderConfig, &mut TemporalHistory) -> Result<RenderOutput, String>,
    {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        self.config.strict = strict;

        let statements = merge_multiline_statements(code);
        let mut did_render = false;
        for stmt in &statements {
            if let Err(e) = self.exec_stmt(stmt, &mut did_render, None) {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false };
            }
        }

        let out = match render_fn(&self.scene, &self.config, &mut self.temporal) {
            Ok(out) => out,
            Err(summary) => {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return EvalResult { ok: false, summary, rendered: false };
            }
        };
        let ok = out.audit.strict_pass;
        let summary = out.summary.clone();
        if !ok && strict {
            self.restore(prev);
            self.history.pop();
            if self.save_on_fail {
                self.last_render = Some(out);
                self.last_probe_summary = None;
                return EvalResult { ok: false, summary, rendered: true };
            }
            return EvalResult { ok: false, summary, rendered: false };
        }
        self.last_render = Some(out);
        self.last_probe_summary = None;
        EvalResult { ok, summary, rendered: true }
    }

    /// Inspect current scene (reuses cached render or lazy probe summary without forcing dense render;
    /// optional `(u,v)` ray probe using cached BVH).
    pub fn inspect(&mut self, probe_uv: Option<(f32, f32)>) -> String {
        let mut text = if let Some(ref r) = self.last_render {
            r.summary.clone()
        } else if let Some(ref s) = self.last_probe_summary {
            s.clone()
        } else {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            let audit = jolteon_cpu::oracle::probe_audit(&self.scene, &bvh, &env, &self.config);
            let s = audit.format_summary(&self.scene, &self.config);
            self.last_probe_summary = Some(s.clone());
            s
        };
        if let Some((u, v)) = probe_uv {
            let bvh = self.get_or_build_bvh();
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            text.push_str(&probe_pixel(&self.scene, &bvh, u, v, aspect));
            text.push('\n');
        }
        text
    }

    /// Export current scene to PNG file, automatically streaming directly to disk for >2MP resolutions.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_png_to_path(&mut self, path: &std::path::Path) -> Result<usize, String> {
        let px = self.config.width as u64 * self.config.height as u64;
        if px > 2_000_000 && self.last_render.is_none() && self.look == jolteon_cpu::look::Look::Default {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
            let writer = std::io::BufWriter::with_capacity(65_536, f);
            let (_, summary) = jolteon_cpu::render_scene_streaming_png(
                &self.scene, &bvh, &env, &self.config, writer,
            )?;
            self.last_probe_summary = Some(summary);
            let n = std::fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
            return Ok(n);
        }
        let b = self.export_png();
        let n = b.len();
        std::fs::write(path, b).map_err(|e| e.to_string())?;
        Ok(n)
    }

    pub fn export_png(&mut self) -> Vec<u8> {
        if self.last_render.is_none() {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            self.last_render = Some(jolteon_cpu::render_scene_with_cache(
                &self.scene, &bvh, &env, &self.config, &mut self.temporal,
            ));
        }
        let r = self.last_render.as_ref().unwrap();
        self.encode_png_with_look(r)
    }

    pub fn export_exr(&mut self) -> Vec<u8> {
        if self.last_render.is_none() {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            self.last_render = Some(jolteon_cpu::render_scene_with_cache(
                &self.scene, &bvh, &env, &self.config, &mut self.temporal,
            ));
        }
        let r = self.last_render.as_ref().unwrap();
        encode_openexr(&r.buffers, &self.scene)
    }

    pub fn export_contact_sheet(&self, kind: &str) -> Result<Vec<u8>, String> {
        render_contact_sheet(&self.scene, &self.config, kind)
    }

    fn exec_stmt(&mut self, stmt: &str, did_render: &mut bool, preload: Option<&std::path::Path>) -> Result<(), String> {
        let s = stmt.trim();
        if s.is_empty() || s.starts_with('#') || s.starts_with("//") { return Ok(()); }

        // Optional `var = rhs`
        let (lhs_var, rhs) = if let Some((l, r)) = split_assignment(s) {
            (Some(l.trim().to_string()), r.trim())
        } else {
            (None, s)
        };

        // Split top-level `+` (e.g. `rig = env(...) + area_light(...) | aim(...) + ...`)
        let add_terms = split_top_level(rhs, '+');
        let mut collected_objs: Vec<usize> = Vec::new();
        for term in add_terms {
            let pipes = split_top_level(term.trim(), '|');
            if pipes.is_empty() { continue; }
            let mut active_target = self.eval_head(pipes[0].trim(), lhs_var.as_deref(), did_render, preload)?;
            for stage in &pipes[1..] {
                self.eval_pipe(stage.trim(), &mut active_target)?;
            }
            if let PipeTarget::Objects(ids) = active_target {
                collected_objs.extend(ids);
            }
        }
        if let Some(vname) = lhs_var {
            if !collected_objs.is_empty() {
                self.vars.insert(vname, collected_objs);
            }
        }
        Ok(())
    }

    fn eval_head(&mut self, expr: &str, lhs_var: Option<&str>, did_render: &mut bool, preload: Option<&std::path::Path>) -> Result<PipeTarget, String> {
        // Existing variable name? e.g. `hero | mat(...) | place(z=0)`
        if !expr.contains('(') {
            if let Some(ids) = self.vars.get(expr).cloned() {
                return Ok(PipeTarget::Objects(ids));
            }
            if let Some(oi) = self.scene.find_object(expr) {
                return Ok(PipeTarget::Objects(vec![oi]));
            }
            return Err(format!("unknown identifier '{expr}'"));
        }

        let (fname, args) = parse_call(expr)?;
        let alias = args.str_kw("as").or(lhs_var).unwrap_or(fname).to_string();

        match fname {
            "import" | "load" => {
                let path = args.str_pos(0).or_else(|| args.str_kw("path")).ok_or("import: missing path")?;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let resolved = if let Some(ref bd) = self.base_dir {
                        let p = std::path::Path::new(path);
                        if p.is_absolute() { p.to_path_buf() } else { bd.join(p) }
                    } else {
                        std::path::PathBuf::from(path)
                    };
                    if let Some(first) = preload {
                        let same = first == resolved || first.canonicalize().is_ok_and(|p| {
                            resolved.canonicalize().is_ok_and(|q| p == q)
                        });
                        if same {
                            return Err(format!("'{path}' is already in load_path; omit load_path and retry the import"));
                        }
                    }
                    let objs = load_scene_path(&mut self.scene, &resolved, &alias)?;
                    self.vars.insert(alias.clone(), objs.clone());
                    Ok(PipeTarget::Objects(objs))
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (path, preload);
                    Err("import(path) requires pre-loading via jolteon_session_load in WASM".into())
                }
            }
            "box" => {
                let sx = args.f32_pos(0).or_else(|| args.f32_kw("sx")).unwrap_or(1.0);
                let sy = args.f32_pos(1).or_else(|| args.f32_kw("sy")).unwrap_or(sx);
                let sz = args.f32_pos(2).or_else(|| args.f32_kw("sz")).unwrap_or(sx);
                let mid = self.scene.add_mesh(make_box(&alias, sx, sy, sz));
                let oi = self.spawn_obj(&alias, mid, &args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "sphere" => {
                let r = args.f32_pos(0).or_else(|| args.f32_kw("r")).unwrap_or(0.5);
                let segs = args.f32_kw("segs").unwrap_or(32.0) as u32;
                let mid = self.scene.add_mesh(make_sphere(&alias, r, segs, segs / 2));
                let oi = self.spawn_obj(&alias, mid, &args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "cyl" | "cylinder" => {
                let r = args.f32_pos(0).or_else(|| args.f32_kw("r")).unwrap_or(0.5);
                let h = args.f32_pos(1).or_else(|| args.f32_kw("h")).unwrap_or(1.0);
                let segs = args.f32_kw("segs").unwrap_or(32.0) as u32;
                let mid = self.scene.add_mesh(make_cylinder(&alias, r, h, segs));
                let oi = self.spawn_obj(&alias, mid, &args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "torus" => {
                let mr = args.f32_pos(0).or_else(|| args.f32_kw("R")).unwrap_or(0.6);
                let tr = args.f32_pos(1).or_else(|| args.f32_kw("r")).unwrap_or(0.2);
                let mid = self.scene.add_mesh(make_torus(&alias, mr, tr, 36, 20));
                let oi = self.spawn_obj(&alias, mid, &args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "plane" => {
                let sz = args.f32_pos(0).or_else(|| args.f32_kw("size")).unwrap_or(10.0);
                let mid = self.scene.add_mesh(make_plane(&alias, sz));
                let oi = self.spawn_obj(&alias, mid, &args, false);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "studio_cyclorama" | "cyclorama" => {
                let sz = args.f32_kw("size").or_else(|| args.f32_pos(0)).unwrap_or(20.0);
                let col = args.vec3_kw("color").unwrap_or([0.14, 0.15, 0.17]);
                let rough = args.f32_kw("rough").unwrap_or(0.85);
                let mut pbr = OpenPbrParams::default();
                pbr.base_color = col;
                pbr.specular_roughness = rough;
                pbr.specular_weight = 0.25;
                let mat_id = self.scene.add_material(Material::from_pbr("studio_cyc", pbr));
                let mid = self.scene.add_mesh(make_studio_cyclorama(&alias, sz));
                let mut obj = SceneObject::new(0, &alias, mid);
                obj.material_override = Some(mat_id);
                obj.is_hero = false;
                let oi = self.scene.add_object(obj);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "env" => {
                let preset_name = args.str_pos(0).or_else(|| args.str_kw("preset")).unwrap_or("studio_soft");
                let preset = match preset_name.to_ascii_lowercase().as_str() {
                    "studio_soft" => EnvPreset::StudioSoft,
                    "studio_3point" => EnvPreset::Studio3Point,
                    "product_dark_rim" => EnvPreset::ProductDarkRim,
                    "arch_overcast" => EnvPreset::ArchOvercast,
                    "clear_day_sky" => EnvPreset::ClearDaySky,
                    "golden_hour_sky" => EnvPreset::GoldenHourSky,
                    "sky" | "physical_sky" => EnvPreset::PhysicalSky {
                        sun_elevation_deg: args.f32_kw("sun_el").unwrap_or(35.0),
                        sun_azimuth_deg: args.f32_kw("sun_az").unwrap_or(40.0),
                        air_density: args.f32_kw("air").unwrap_or(1.0),
                        dust_density: args.f32_kw("dust").unwrap_or(1.0),
                        ozone_density: args.f32_kw("ozone").unwrap_or(1.0),
                        altitude_m: args.f32_kw("alt").unwrap_or(0.0),
                    },
                    "solid" => EnvPreset::Solid(Vec3::from_array(args.vec3_kw("color").unwrap_or([0.15, 0.15, 0.16]))),
                    other if other.ends_with(".hdr") || other.ends_with(".pic") => {
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let p = std::path::Path::new(preset_name);
                            let resolved = if p.is_absolute() || p.exists() {
                                p.to_path_buf()
                            } else if let Some(ref bd) = self.base_dir {
                                bd.join(p)
                            } else {
                                p.to_path_buf()
                            };
                            let bytes = std::fs::read(&resolved)
                                .map_err(|e| format!("env hdr '{}': {e}", resolved.display()))?;
                            EnvPreset::Hdri(jolteon_cpu::env::load_radiance_hdr(preset_name, &bytes)?)
                        }
                        #[cfg(target_arch = "wasm32")]
                        { EnvPreset::StudioSoft }
                    }
                    _ => EnvPreset::StudioSoft,
                };
                self.scene.env.preset = preset;
                if let Some(ev) = args.f32_kw("ev") { self.scene.env.exposure_ev = ev; }
                if let Some(rot) = args.f32_kw("rot") { self.scene.env.rotation_deg = rot; }
                Ok(PipeTarget::None)
            }
            "area_light" => {
                let lname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("area");
                let sz = args.vec2_kw("size").unwrap_or([2.0, 2.0]);
                let col = if let Some(c) = args.vec3_kw("color") {
                    Vec3::from_array(c)
                } else if let Some(k) = args.f32_kw("temp") {
                    kelvin_to_rgb(k)
                } else {
                    Vec3::ONE
                };
                let power = if let Some(p) = args.f32_kw("power") {
                    p
                } else if let Some(ev) = args.f32_kw("ev") {
                    2.0f32.powf(ev) * 18.0
                } else {
                    250.0
                };
                let pos = Vec3::from_array(args.vec3_kw("pos").unwrap_or([3.0, -3.0, 4.0]));
                let target = Vec3::from_array(args.vec3_kw("target").unwrap_or([0.0, 0.0, 0.5]));
                let li = self.scene.lights.len();
                self.scene.lights.push(Light::area_rect(lname, pos, target, sz[0], sz[1], col, power));
                Ok(PipeTarget::Light(li))
            }
            "sun_light" => {
                let lname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("sun");
                let az = args.f32_kw("az").unwrap_or(35.0) * (PI / 180.0);
                let el = args.f32_kw("el").unwrap_or(42.0) * (PI / 180.0);
                let dir_to_sun = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalize();
                let col = args.vec3_kw("color").map(Vec3::from_array)
                    .or_else(|| args.f32_kw("temp").map(kelvin_to_rgb))
                    .unwrap_or(Vec3::ONE);
                let power = args.f32_kw("power").unwrap_or(4.5);
                let angle = args.f32_kw("angle").unwrap_or(0.53);
                let li = self.scene.lights.len();
                self.scene.lights.push(Light::sun(lname, dir_to_sun, col, power, angle));
                Ok(PipeTarget::Light(li))
            }
            "point_light" => {
                let lname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("point");
                let pos = Vec3::from_array(args.vec3_kw("pos").unwrap_or([2.0, -2.0, 3.0]));
                let col = args.vec3_kw("color").map(Vec3::from_array)
                    .or_else(|| args.f32_kw("temp").map(kelvin_to_rgb))
                    .unwrap_or(Vec3::ONE);
                let power = args.f32_kw("power").unwrap_or(150.0);
                let radius = args.f32_kw("radius").unwrap_or(0.05);
                let li = self.scene.lights.len();
                self.scene.lights.push(Light::point(lname, pos, col, power, radius));
                Ok(PipeTarget::Light(li))
            }
            "clear_lights" => {
                self.scene.lights.clear();
                Ok(PipeTarget::None)
            }
            "camera" => {
                if let Some(fov) = args.f32_kw("fov") { self.scene.camera.fov_y_deg = fov.clamp(5.0, 140.0); }
                if let Some(lens) = args.f32_kw("lens") {
                    let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
                    self.scene.camera.set_lens_mm(lens, args.f32_kw("sensor").unwrap_or(36.0), aspect);
                }
                if let Some(fs) = args.f32_kw("fstop") { self.scene.camera.f_stop = fs; }
                if let Some(sh) = args.vec2_kw("shift") { self.scene.camera.shift_x = sh[0]; self.scene.camera.shift_y = sh[1]; }
                if let Some(p) = args.vec3_kw("pos") { self.scene.camera.pos = Vec3::from_array(p); }
                if let Some(t) = args.vec3_kw("target") { self.scene.camera.target = Vec3::from_array(t); }
                if let Some(fd) = args.f32_kw("focus") { self.scene.camera.focus_distance = fd; }
                Ok(PipeTarget::Camera)
            }
            "render" => {
                if let Some(eng) = args.str_kw("engine").or_else(|| args.str_kw("mode")) {
                    self.config.engine = match eng.to_ascii_lowercase().as_str() {
                        "pt" | "path" | "cycles" => RenderEngineKind::Path,
                        "realtime" | "rt" | "live" => RenderEngineKind::Realtime,
                        _ => RenderEngineKind::Fast,
                    };
                }
                if let Some(res) = args.vec2_kw("res") {
                    self.config.width = (res[0] as u32).clamp(32, 4096);
                    self.config.height = (res[1] as u32).clamp(32, 4096);
                }
                if let Some(w) = args.f32_kw("w") { self.config.width = (w as u32).clamp(32, 4096); }
                if let Some(h) = args.f32_kw("h") { self.config.height = (h as u32).clamp(32, 4096); }
                if let Some(spp) = args.f32_kw("spp") { self.config.spp = (spp as u32).clamp(1, 4096); }
                if let Some(taa) = args.f32_kw("taa") { self.config.taa_frames = (taa as u32).clamp(1, 32); }
                if let Some(csm) = args.f32_kw("csm") { self.config.csm_cascades = (csm as u32).clamp(1, 4); }
                if let Some(fxaa) = args.bool_kw("fxaa") { self.config.fxaa_enabled = fxaa; }
                if let Some(sc) = args.f32_kw("rt_scale").or_else(|| args.f32_kw("scale")) {
                    self.config.rt_render_scale = sc.clamp(0.5, 1.0);
                }
                if let Some(sh) = args.f32_kw("sharpen").or_else(|| args.f32_kw("cas")) {
                    self.config.rt_sharpen = sh.clamp(0.0, 1.0);
                }
                if let Some(b) = args.f32_kw("bounces") { self.config.max_bounces = (b as u32).clamp(1, 16); }
                if let Some(t) = args.str_kw("tone").and_then(ToneMapper::from_str_opt) { self.config.tonemap = t; }
                if let Some(d) = args.str_kw("denoise") {
                    self.config.denoise = match d.to_ascii_lowercase().as_str() {
                        "off" | "none" => DenoiseMode::Off,
                        "fast" | "3x3" => DenoiseMode::Fast3x3,
                        _ => DenoiseMode::Atrous5x5,
                    };
                }
                if let Some(ev) = args.f32_kw("ev") { self.config.exposure_ev = ev; }
                if let Some(ae) = args.bool_kw("auto_ev") { self.config.auto_exposure = ae; }
                if let Some(bl) = args.f32_kw("bloom") { self.config.bloom_strength = bl; }
                if let Some(ssr) = args.bool_kw("ssr") { self.config.ssr_enabled = ssr; }
                if let Some(ss) = args.bool_kw("ssilvb") { self.config.ssilvb_enabled = ss; }
                if let Some(tr) = args.bool_kw("transparent") { self.config.transparent_bg = tr; }
                if let Some(ih) = args.bool_kw("include_hulls") { self.config.include_collision_hulls = ih; }
                if let Some(lod) = args.f32_kw("lod") { self.config.lod_level = lod as u8; }
                if let Some(seed) = args.f32_kw("seed") { self.config.seed = seed as u32; }
                if let Some(st) = args.bool_kw("strict") { self.config.strict = st; }
                *did_render = true;
                Ok(PipeTarget::None)
            }
            other => Err(format!("unknown function '{other}'")),
        }
    }

    fn spawn_obj(&mut self, name: &str, mesh_idx: usize, args: &CallArgs, is_hero: bool) -> usize {
        let mut obj = SceneObject::new(0, name, mesh_idx);
        obj.is_hero = is_hero;
        let mut t = Vec3::from_array(args.vec3_kw("at").unwrap_or([0.0, 0.0, 0.0]));
        if let Some(z0) = args.f32_kw("z0") {
            let b = self.scene.meshes[mesh_idx].bounds;
            t.z = z0 - b.min.z;
        }
        let rot = args.vec3_kw("rot").unwrap_or([0.0, 0.0, 0.0]);
        let m = Mat4::from_translation(t) * Mat4::from_euler_deg(rot[0], rot[1], rot[2]);
        obj.set_transform(m);
        self.scene.add_object(obj)
    }

    fn eval_pipe(&mut self, stage: &str, target: &mut PipeTarget) -> Result<(), String> {
        let (fname, args) = parse_call(stage)?;
        match (fname, target) {
            ("mat", PipeTarget::Objects(ids)) => {
                let mname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("custom");
                // only_slot=true (with from=): replace only the triangles that use the source material,
                // leaving the asset's other slots alone. Default (false) keeps the whole-object override.
                let only_slot = args.bool_kw("only_slot").unwrap_or(false);
                let mut source_idx: Option<u32> = None;
                let mut mat = if let Some(arg) = args.kw.get("from") {
                    let ArgVal::Str(name) = arg else { return Err("mat(from=...) requires a quoted material name".into()); };
                    let mut matches = self.scene.materials.iter().enumerate().filter(|(_, m)| m.name == *name);
                    let (si, source) = matches.next().ok_or_else(|| format!("unknown material '{name}'"))?;
                    if matches.next().is_some() { return Err(format!("ambiguous material name '{name}'")); }
                    source_idx = Some(si as u32);
                    let mut copy = source.clone();
                    copy.name = mname.to_string();
                    copy
                } else {
                    if only_slot { return Err("mat(only_slot=true) requires from=\"<material slot>\"".into()); }
                    Material::preset(mname)
                };
                if let Some(c) = args.vec3_kw("base").or_else(|| args.vec3_kw("color")) { mat.pbr.base_color = c; }
                if let Some(m) = args.f32_kw("metallic").or_else(|| args.f32_kw("metal")) { mat.pbr.base_metalness = m; }
                if let Some(r) = args.f32_kw("rough").or_else(|| args.f32_kw("roughness")) { mat.pbr.specular_roughness = r; }
                if let Some(dr) = args.f32_kw("diff_rough") { mat.pbr.base_diffuse_roughness = dr; }
                if let Some(a) = args.f32_kw("aniso") { mat.pbr.specular_anisotropy = a; }
                if let Some(ior) = args.f32_kw("ior") { mat.pbr.specular_ior = ior; }
                if let Some(tr) = args.f32_kw("trans").or_else(|| args.f32_kw("transmission")) { mat.pbr.transmission_weight = tr; }
                if let Some(tc) = args.vec3_kw("trans_color") { mat.pbr.transmission_color = tc; }
                if let Some(co) = args.f32_kw("coat") { mat.pbr.coat_weight = co; }
                if let Some(cr) = args.f32_kw("coat_rough") { mat.pbr.coat_roughness = cr; }
                if let Some(fz) = args.f32_kw("fuzz").or_else(|| args.f32_kw("sheen")) { mat.pbr.fuzz_weight = fz; }
                if let Some(ir) = args.f32_kw("irid") { mat.pbr.thin_film_weight = ir; }
                if let Some(em) = args.f32_kw("emission") { mat.pbr.emission_luminance = em; }
                if let Some(ec) = args.vec3_kw("emission_color") { mat.pbr.emission_color = ec; }
                if let Some(arg) = args.kw.get("dispersion") {
                    match arg {
                        ArgVal::Num(d) if d.is_finite() && *d >= 0.0 => mat.pbr.transmission_dispersion = *d,
                        _ => return Err("dispersion must be a finite nonnegative number".into()),
                    }
                }
                if let Some(arg) = args.kw.get("shader_file") {
                    if args.kw.contains_key("shader") { return Err("choose either shader or shader_file".into()); }
                    let ArgVal::Str(path) = arg else { return Err("shader_file requires a quoted path".into()); };
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let path = self.base_dir.as_deref().unwrap_or(std::path::Path::new(".")).join(path);
                        let source = std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
                        mat.svm = shader::compile(&source).map_err(|e| format!("{}: {e}", path.display()))?;
                    }
                    #[cfg(target_arch = "wasm32")]
                    return Err(format!("shader_file '{path}' requires a native filesystem; use inline shader source in WASM"));
                }
                if let Some(arg) = args.kw.get("shader") {
                    let ArgVal::Str(source) = arg else { return Err("shader requires a quoted surface program".into()); };
                    mat.svm = shader::compile(source)?;
                }
                mat.pbr.recompute_flags();
                let mid = self.scene.add_material(mat);
                if let (true, Some(src)) = (only_slot, source_idx) {
                    let mut remapped: BTreeMap<usize, usize> = BTreeMap::new();
                    for &oi in ids.iter() {
                        let Some(o) = self.scene.objects.get(oi) else { continue };
                        match o.material_override {
                            Some(ov) if ov == src => { self.scene.objects[oi].material_override = Some(mid); continue; }
                            Some(_) => continue, // the source slot is not visible under another override
                            None => {}
                        }
                        let mi = o.mesh_idx;
                        let new_mi = if let Some(&n) = remapped.get(&mi) { n } else {
                            if !self.scene.meshes[mi].tri_materials.contains(&src) { continue; }
                            let mut m = (*self.scene.meshes[mi]).clone();
                            for t in m.tri_materials.iter_mut() { if *t == src { *t = mid; } }
                            let n = self.scene.add_mesh(m);
                            remapped.insert(mi, n);
                            n
                        };
                        self.scene.objects[oi].mesh_idx = new_mi;
                    }
                } else {
                    for &oi in ids.iter() {
                        if let Some(o) = self.scene.objects.get_mut(oi) {
                            o.material_override = Some(mid);
                        }
                    }
                }
                Ok(())
            }
            ("place" | "ground", PipeTarget::Objects(ids)) => {
                // Compute combined world AABB of target objects
                let mut b = jolteon_ir::Aabb::EMPTY;
                for &oi in ids.iter() { b.grow_aabb(self.scene.object_bounds(oi)); }
                let mut delta = Vec3::ZERO;
                if let Some(x) = args.f32_kw("x") { delta.x = x - b.center().x; }
                if let Some(y) = args.f32_kw("y") { delta.y = y - b.center().y; }
                if let Some(z) = args.f32_kw("z").or_else(|| args.f32_pos(0)) { delta.z = z - b.min.z; }
                let tm = Mat4::from_translation(delta);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = tm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("move", PipeTarget::Objects(ids)) => {
                let dx = args.f32_pos(0).or_else(|| args.f32_kw("x")).unwrap_or(0.0);
                let dy = args.f32_pos(1).or_else(|| args.f32_kw("y")).unwrap_or(0.0);
                let dz = args.f32_pos(2).or_else(|| args.f32_kw("z")).unwrap_or(0.0);
                let tm = Mat4::from_translation(Vec3::new(dx, dy, dz));
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = tm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("rot", PipeTarget::Objects(ids)) => {
                let rx = args.f32_pos(0).or_else(|| args.f32_kw("x")).unwrap_or(0.0);
                let ry = args.f32_pos(1).or_else(|| args.f32_kw("y")).unwrap_or(0.0);
                let rz = args.f32_pos(2).or_else(|| args.f32_kw("z")).unwrap_or(0.0);
                let rm = Mat4::from_euler_deg(rx, ry, rz);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = rm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("scale", PipeTarget::Objects(ids)) => {
                let sx = args.f32_pos(0).unwrap_or(1.0);
                let sy = args.f32_pos(1).unwrap_or(sx);
                let sz = args.f32_pos(2).unwrap_or(sx);
                let sm = Mat4::from_scale(Vec3::new(sx, sy, sz));
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = sm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("shadow_catcher", PipeTarget::Objects(ids)) => {
                let flag = args.bool_pos(0).unwrap_or(true);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        o.is_shadow_catcher = flag;
                        if flag { o.is_hero = false; }
                    }
                }
                Ok(())
            }
            ("hero", PipeTarget::Objects(ids)) => {
                let flag = args.bool_pos(0).unwrap_or(true);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) { o.is_hero = flag; }
                }
                Ok(())
            }
            ("aim", PipeTarget::Light(li)) => {
                let target_b = self.resolve_bounds(args.ident_pos(0));
                let center = if target_b.is_valid() { target_b.center() } else { Vec3::ZERO };
                let az = args.f32_kw("az").unwrap_or(38.0) * (PI / 180.0);
                let el = args.f32_kw("el").unwrap_or(42.0) * (PI / 180.0);
                let dist = args.f32_kw("dist").unwrap_or((target_b.extent().len() * 2.2).max(4.0));
                let offset = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()) * dist;
                if let Some(light) = self.scene.lights.get_mut(*li) {
                    light.pos = center + offset;
                    light.dir = (center - light.pos).normalize();
                    if matches!(light.kind, LightKind::Sun { .. }) {
                        light.dir = (-offset).normalize();
                    }
                }
                Ok(())
            }
            ("frame", PipeTarget::Camera) => {
                let target_b = self.resolve_bounds(args.ident_pos(0));
                let fill = args.f32_kw("fill").unwrap_or(0.72);
                let az = args.f32_kw("az").unwrap_or(32.0);
                let el = args.f32_kw("el").unwrap_or(22.0);
                let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
                self.scene.camera.frame_aabb(target_b, fill, az, el, aspect);
                Ok(())
            }
            _ => Err(format!("pipe stage '{fname}' not applicable to target")),
        }
    }

    fn resolve_bounds(&self, ident: Option<&str>) -> jolteon_ir::Aabb {
        if let Some(name) = ident {
            if let Some(ids) = self.vars.get(name) {
                let mut b = jolteon_ir::Aabb::EMPTY;
                for &oi in ids {
                    let o = &self.scene.objects[oi];
                    if !o.is_collision_hull && o.lod_level == self.config.lod_level {
                        b.grow_aabb(self.scene.object_bounds(oi));
                    }
                }
                if b.is_valid() { return b; }
            }
            if let Some(oi) = self.scene.find_object(name) {
                return self.scene.object_bounds(oi);
            }
        }
        self.scene.hero_bounds(self.config.include_collision_hulls, self.config.lod_level)
    }
}

enum PipeTarget {
    None,
    Objects(Vec<usize>),
    Light(usize),
    Camera,
}

// ─────────────────────────────────────────────────────────────────────────────
// Lightweight Zero-Dep DSL Parser Helpers
// ─────────────────────────────────────────────────────────────────────────────

fn merge_multiline_statements(code: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw_line in code.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() { continue; }
        if (line.starts_with('|') || line.starts_with('+')) && !out.is_empty() {
            let last = out.last_mut().unwrap();
            last.push(' ');
            last.push_str(line);
        } else {
            out.push(line.to_string());
        }
    }
    out
}

fn split_assignment(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut in_str = false;
    for (i, ch) in s.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => depth -= 1,
            '=' if !in_str && depth == 0 => {
                let lhs = s[..i].trim();
                if !lhs.is_empty() && lhs.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    return Some((lhs, &s[i + 1..]));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

fn split_top_level(s: &str, delim: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => depth -= 1,
            c if c == delim && !in_str && depth == 0 => {
                out.push(&s[start..i]);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

#[derive(Clone, Debug)]
enum ArgVal {
    Str(String),
    Num(f32),
    Bool(bool),
    Ident(String),
    Tuple(Vec<f32>),
}

struct CallArgs {
    pos: Vec<ArgVal>,
    kw: BTreeMap<String, ArgVal>,
}

impl CallArgs {
    fn str_pos(&self, i: usize) -> Option<&str> {
        match self.pos.get(i)? { ArgVal::Str(s) => Some(s), _ => None }
    }
    fn ident_pos(&self, i: usize) -> Option<&str> {
        match self.pos.get(i)? { ArgVal::Ident(s) | ArgVal::Str(s) => Some(s), _ => None }
    }
    fn f32_pos(&self, i: usize) -> Option<f32> {
        match self.pos.get(i)? { ArgVal::Num(n) => Some(*n), _ => None }
    }
    fn bool_pos(&self, i: usize) -> Option<bool> {
        match self.pos.get(i)? { ArgVal::Bool(b) => Some(*b), _ => None }
    }
    fn str_kw(&self, k: &str) -> Option<&str> {
        match self.kw.get(k)? { ArgVal::Str(s) | ArgVal::Ident(s) => Some(s), _ => None }
    }
    fn f32_kw(&self, k: &str) -> Option<f32> {
        match self.kw.get(k)? { ArgVal::Num(n) => Some(*n), _ => None }
    }
    fn bool_kw(&self, k: &str) -> Option<bool> {
        match self.kw.get(k)? { ArgVal::Bool(b) => Some(*b), _ => None }
    }
    fn vec2_kw(&self, k: &str) -> Option<[f32; 2]> {
        match self.kw.get(k)? { ArgVal::Tuple(v) if v.len() >= 2 => Some([v[0], v[1]]), _ => None }
    }
    fn vec3_kw(&self, k: &str) -> Option<[f32; 3]> {
        match self.kw.get(k)? { ArgVal::Tuple(v) if v.len() >= 3 => Some([v[0], v[1], v[2]]), _ => None }
    }
}

fn parse_call(s: &str) -> Result<(&str, CallArgs), String> {
    let s = s.trim();
    let Some(lp) = s.find('(') else { return Err(format!("expected call 'name(...)', got '{s}'")); };
    if !s.ends_with(')') { return Err(format!("missing closing ')' in '{s}'")); }
    let fname = s[..lp].trim();
    let inner = s[lp + 1..s.len() - 1].trim();
    let mut pos = Vec::new();
    let mut kw = BTreeMap::new();
    if !inner.is_empty() {
        for raw_arg in split_top_level(inner, ',') {
            let a = raw_arg.trim();
            if a.is_empty() { continue; }
            if let Some((k, v)) = split_assignment(a) {
                kw.insert(k.trim().to_string(), parse_val(v.trim())?);
            } else {
                pos.push(parse_val(a)?);
            }
        }
    }
    Ok((fname, CallArgs { pos, kw }))
}

fn parse_val(s: &str) -> Result<ArgVal, String> {
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        return Ok(ArgVal::Str(s[1..s.len() - 1].to_string()));
    }
    if s == "true" { return Ok(ArgVal::Bool(true)); }
    if s == "false" { return Ok(ArgVal::Bool(false)); }
    if (s.starts_with('(') && s.ends_with(')')) || (s.starts_with('[') && s.ends_with(']')) {
        let inner = &s[1..s.len() - 1];
        let mut nums = Vec::new();
        for part in inner.split(',') {
            let p = part.trim();
            if !p.is_empty() {
                nums.push(p.parse::<f32>().map_err(|_| format!("bad tuple number '{p}'"))?);
            }
        }
        return Ok(ArgVal::Tuple(nums));
    }
    if let Ok(n) = s.parse::<f32>() {
        return Ok(ArgVal::Num(n));
    }
    Ok(ArgVal::Ident(s.to_string()))
}
