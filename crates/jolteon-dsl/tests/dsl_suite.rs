use jolteon_dsl::{gbnf_grammar, spec_text, Session};

#[test]
fn test_dsl_pipe_session_and_cow_tx() {
    assert!(spec_text().contains("Jolteon-Pipe"));
    assert!(gbnf_grammar().contains("root ::="));

    let mut sess = Session::new();
    let script = r#"
        stage = studio_cyclorama(size=20, color=(0.14, 0.15, 0.17), rough=0.85)
        hero = torus(0.65, 0.22, z0=0.05) | mat("brushed_steel", base=(0.70, 0.74, 0.80), metallic=0.95, rough=0.22, aniso=0.5)
        rig = env("studio_soft", ev=0.0, rot=35)
            + area_light("key", size=(2.5, 1.5), ev=4.0, temp=5600) | aim(hero, az=38, el=42, dist=5)
            + area_light("rim", size=(1.0, 3.0), ev=3.2, temp=7500) | aim(hero, az=-140, el=25, dist=4.5)
        cam = camera(fov=42) | frame(hero, fill=0.68, az=32, el=24)
        render(engine="fast", res=(128, 128), tone="agx", strict=true)
    "#;
    let out = sess.eval(script, true);
    assert!(out.ok, "DSL eval failed:\n{}", out.summary);
    assert!(out.summary.contains("strict=PASS"));

    // Checkpoint, mutate into broken camera (strict rollback), then restore
    sess.checkpoint("good");
    let bad = sess.eval(r#"camera(pos=(0, 0, 100), target=(0, 0, 200))"#, true);
    assert!(!bad.ok, "off-screen camera should fail strict");
    // Auto-rollback preserved the working scene!
    let check = sess.inspect(Some((0.5, 0.5)));
    assert!(check.contains("probe(0.500,0.500):"));

    sess.rollback("good").expect("rollback ok");
    let png = sess.export_png();
    assert_eq!(&png[0..4], &[137, 80, 78, 71]);
    let sheet = sess.export_contact_sheet("4view").expect("4view sheet");
    assert_eq!(&sheet[0..4], &[137, 80, 78, 71]);

    // Move 37 lazy probe-first eval + lazy pixel materialization on export
    let mut probe_sess = Session::new();
    let pr = probe_sess.eval_probe(script, true);
    assert!(pr.ok, "eval_probe failed:\n{}", pr.summary);
    assert!(!pr.rendered, "eval_probe must not allocate dense framebuffer");
    assert!(probe_sess.last_render.is_none());
    let insp = probe_sess.inspect(Some((0.5, 0.5)));
    assert!(insp.contains("probe(0.500,0.500):"));
    assert!(probe_sess.last_render.is_none(), "inspect after eval_probe must stay lazy");
    // Forced strict failure in eval_probe rolls back atomically
    let bad_p = probe_sess.eval_probe(r#"render(engine="fast", res=(128, 128), ev=9.0, strict=true)"#, true);
    assert!(!bad_p.ok, "ev=9.0 should fail strict in eval_probe");
    // Lazy materialization on export_png
    let lazy_png = probe_sess.export_png();
    assert_eq!(&lazy_png[0..4], &[137, 80, 78, 71]);
    assert!(probe_sess.last_render.is_some());
}

#[test]
fn shader_variant_keeps_source_material_and_texture_bindings() {
    use jolteon_ir::Material;
    let mut session = Session::new();
    let mut source = Material::preset("ceramic");
    source.name = "Paint".into();
    source.textures.uv_transform.scale = [2.0, 3.0];
    let original = session.scene.add_material(source);
    let result = session.eval_probe(r#"
        hero = sphere(0.4) | mat("paint_variant", from="Paint", shader="base=base*0.5; rough=x(uv)")
        camera(fov=45) | frame(hero)
    "#, false);
    assert!(!result.summary.starts_with("ERR"), "{}", result.summary);
    let mat_idx = session.scene.objects[session.vars["hero"][0]].material_override.unwrap();
    let material = &session.scene.materials[mat_idx as usize];
    assert_eq!(material.textures.uv_transform.scale, [2.0, 3.0]);
    assert!(!material.svm.is_empty());
    assert!(session.scene.materials[original as usize].svm.is_empty());
}

#[test]
fn a_failed_decode_does_not_install_partial_materials_or_consume_undo() {
    let mut session = Session::new();
    let count = session.scene.materials.len();
    let bytes = br#"{"asset":{"version":"2.0"},"materials":[{"name":"first"},{"extras":{"jolteon_shader":42}}]}"#;
    let error = session.load_bytes("hinge", "gltf", bytes).unwrap_err();
    assert!(error.contains("must be text"), "{error}");
    assert_eq!(session.scene.materials.len(), count);
    assert!(!session.vars.contains_key("hinge"));
    assert!(session.undo().is_err());
}

#[test]
fn mat_from_only_slot_replaces_just_that_slot() {
    use jolteon_ir::Material;
    let mut session = Session::new();
    let r = session.eval_probe("hero = sphere(0.4)\ncamera(fov=45) | frame(hero)", false);
    assert!(!r.summary.starts_with("ERR"), "{}", r.summary);
    let mut concrete = Material::preset("ceramic");
    concrete.name = "cr_concrete".into();
    let mut yellow = Material::preset("ceramic");
    yellow.name = "cr_yellow".into();
    let a = session.scene.add_material(concrete);
    let b = session.scene.add_material(yellow);
    let oi = session.vars["hero"][0];
    let mi = session.scene.objects[oi].mesh_idx;
    let mut m = (*session.scene.meshes[mi]).clone();
    m.tri_materials = (0..m.indices.len()).map(|i| if i % 2 == 0 { a } else { b }).collect();
    session.scene.meshes[mi] = std::sync::Arc::new(m);
    session.scene.objects[oi].material_override = None;

    let r = session.eval_probe(r#"hero | mat("blue", from="cr_concrete", only_slot=true, base=(0.2, 0.4, 0.9))"#, false);
    assert!(!r.summary.starts_with("ERR"), "{}", r.summary);
    let o = &session.scene.objects[oi];
    assert!(o.material_override.is_none(), "only_slot must not override the whole object");
    let tm = &session.scene.meshes[o.mesh_idx].tri_materials;
    let blue = session.scene.materials.iter().position(|m| m.name == "blue").unwrap() as u32;
    assert!(tm.iter().all(|&t| t == blue || t == b), "other slots must stay");
    assert_eq!(tm.iter().filter(|&&t| t == b).count(), tm.len() / 2);
    assert!(!tm.contains(&a));

    // default (no only_slot): whole-object override as before
    let r = session.eval_probe(r#"hero | mat("all", from="cr_yellow")"#, false);
    assert!(!r.summary.starts_with("ERR"), "{}", r.summary);
    assert!(session.scene.objects[oi].material_override.is_some());

    let r = session.eval_probe(r#"hero | mat("x", only_slot=true)"#, false);
    assert!(r.summary.contains("only_slot"), "{}", r.summary);
}
