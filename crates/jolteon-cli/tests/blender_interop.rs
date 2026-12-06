//! Exercise the installed Blender exporter and the user-facing .blend render command.
use jolteon_cpu::{blender_bridge, loaders::load_scene_path};
use jolteon_ir::Scene;
use std::{fs, path::Path, process::Command};

struct TempDir(std::path::PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn saved_blender_scene_keeps_materials_procedurals_and_camera_optics() {
    if !blender_bridge::available() {
        assert!(
            std::env::var_os("JOLTEON_REQUIRE_BLENDER").is_none(),
            "Blender required for this test"
        );
        return;
    }
    let work =
        TempDir(std::env::temp_dir().join(format!("jolteon-blender-test-{}", std::process::id())));
    fs::create_dir(&work.0).unwrap();
    let blend = work.0.canonicalize().unwrap().join("materials.blend");
    let blender = std::env::var_os("BLENDER_BIN").unwrap_or_else(|| {
        let mac = Path::new("/Applications/Blender.app/Contents/MacOS/Blender");
        if mac.exists() {
            mac.as_os_str().into()
        } else {
            "blender".into()
        }
    });
    let generated = Command::new(blender)
        .args([
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python-expr",
            include_str!("blender_fixture.py"),
            "--",
        ])
        .arg(&blend)
        .output()
        .unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let source = fs::read(&blend).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_jolteon"))
        .current_dir(&work.0)
        .args([
            "render",
            "materials.blend",
            "--backend",
            "cpu",
            "--mode",
            "pt",
            "--res",
            "64x64",
            "--spp",
            "8",
            "--no-strict",
            "--out",
            "scene.png",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(work.0.join("scene.png").is_file());
    assert_eq!(
        fs::read(&blend).unwrap(),
        source,
        "export changed the blend file"
    );
    let glb = fs::read_dir(work.0.join(".jolteon_cache"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|ext| ext == "glb"))
        .unwrap();
    let mut scene = Scene::default();
    load_scene_path(&mut scene, &glb, "evaluated").unwrap();
    assert!(scene.camera_from_asset);
    assert_eq!(scene.camera.focal_length_mm, 45.0);
    assert_eq!(scene.camera.aperture_blades, 3);
    assert!((scene.camera.aperture_rotation - 0.25).abs() < 1e-5);
    assert!((scene.camera.aperture_ratio - 1.5).abs() < 1e-5);
    assert!((scene.camera.f_stop - 1.4).abs() < 1e-5);
    assert!((scene.camera.focus_distance - (25.0f32 + 0.8 * 0.8).sqrt()).abs() < 1e-3);
    let mesh_of = |name| {
        let object = scene.objects.iter().find(|obj| obj.name == name).unwrap();
        &scene.meshes[object.mesh_idx as usize]
    };
    let material_of = |name| {
        let mesh = mesh_of(name);
        &scene.materials[mesh.tri_materials[0] as usize]
    };
    assert_eq!(scene.view_transform, Some(jolteon_ir::ToneMapper::Filmic));
    let sampling = scene.cycles_sampling.unwrap();
    assert_eq!(sampling.max_bounces, 0);
    assert_eq!(sampling.direct_clamp, 4.0);
    let slat = scene.objects.iter().find(|o| o.name == "Posed slat").unwrap();
    assert!(!slat.casts_shadow);
    let mesh = mesh_of("Posed slat");
    let center_x = mesh.positions.iter().map(|&v| slat.transform.transform_point(v).x).sum::<f32>()
        / mesh.positions.len() as f32;
    assert!((center_x - 0.75).abs() < 1e-4, "posed center {center_x}");
    let lamp = scene.lights.iter().find(|l| l.name == "Warm lamp").unwrap();
    assert_eq!(lamp.power, 21.0);
    assert_eq!(lamp.falloff_smooth, 0.5);
    assert!(lamp.color.x > 1.1 && lamp.color.z < 0.8);
    assert!(matches!(lamp.kind, jolteon_ir::LightKind::Point { radius } if radius == 0.125));
    let floor = &material_of("Floor").pbr;
    assert_ne!(floor.flags & jolteon_ir::LOBE_ASHIKHMIN_VELVET, 0);
    assert_ne!(floor.flags & jolteon_ir::LOBE_GLOSSY_TINT, 0);
    assert!((floor.fuzz_weight - 0.25).abs() < 1e-5);
    assert!((floor.base_color[0] - 0.15).abs() < 1e-5);
    let panel = scene.lights.iter().find(|light| light.name == "Directional panel").unwrap();
    assert!(panel.visible_camera);
    assert!(panel.dir.z < -0.99);
    let radiance = |x| panel.emitted_radiance(jolteon_ir::Vec3::new(x, 0.0, -0.6), &scene.textures);
    assert!(radiance(0.8).x > 1.5);
    assert!(radiance(-0.8).x < 0.05);
    let glass = material_of("Dispersive glass");
    assert_eq!(glass.pbr.transmission_dispersion, 0.5);
    assert_eq!(glass.pbr.transmission_weight, 1.0);
    let paint = material_of("Layered paint");
    let mesh = mesh_of("Layered paint");
    let [a, b, c] = mesh.indices[mesh.indices.len() / 2].map(|i| mesh.uvs[i as usize]);
    let roughness_map = paint.textures.metallic_roughness.map_or(1.0, |id| {
        scene.textures[id as usize]
            .sample_nearest((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0)
            .y
    });
    let roughness = paint.pbr.specular_roughness * roughness_map;
    assert!((roughness - 0.3).abs() < 0.01, "paint roughness {roughness}");
    assert_eq!(paint.pbr.base_metalness, 1.0);
    let ceramic = material_of("Noise ceramic");
    assert!(ceramic.textures.normal.is_some());
    assert!(!ceramic.svm.is_empty());
    for id in [
        ceramic.textures.base_color,
        ceramic.textures.metallic_roughness,
    ] {
        let image = &scene.textures[id.unwrap() as usize];
        assert_eq!(image.width, 512);
        let (min, max) = image
            .rgba8
            .chunks_exact(4)
            .map(|p| p[1])
            .fold((255u8, 0u8), |(lo, hi), v| (lo.min(v), hi.max(v)));
        assert!(
            max.saturating_sub(min) > 32,
            "expected a spatially varying bake"
        );
    }
}
