"""Generate a small real .blend with assigned materials, spatial nodes, and a focus target."""
import sys
import bpy
from mathutils import Vector

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
scene = bpy.context.scene
scene.render.resolution_x = scene.render.resolution_y = 256

def sphere(name, x):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.65, location=(x, 0, 0.7))
    obj = bpy.context.object
    obj.name = name
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    obj.data.materials.append(mat)
    return obj, mat, mat.node_tree.nodes.get("Principled BSDF")

glass, mat, p = sphere("Dispersive glass", -0.7)
p.inputs["Transmission Weight"].default_value = 1
p.inputs["IOR"].default_value = 1.55
p.inputs["Roughness"].default_value = 0.02
absorption = mat.node_tree.nodes.new("ShaderNodeVolumeAbsorption")
mat.node_tree.links.new(absorption.outputs[0], mat.node_tree.get_output_node("CYCLES").inputs["Volume"])
mat["jolteon_dispersion"] = 0.5
if p.inputs.get("Transmission Dispersion Scale"):
    p.inputs["Transmission Dispersion Scale"].default_value = 1
    p.inputs["Transmission Dispersion Abbe Number"].default_value = 40

ceramic, mat, p = sphere("Noise ceramic", 0.7)
tree = mat.node_tree
noise = tree.nodes.new("ShaderNodeTexNoise")
ramp = tree.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.01, 0.05, 0.4, 1)
ramp.color_ramp.elements[1].color = (0.95, 0.65, 0.02, 1)
tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
tree.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
tree.links.new(noise.outputs["Fac"], p.inputs["Roughness"])
bump = tree.nodes.new("ShaderNodeBump")
tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
tree.links.new(bump.outputs["Normal"], p.inputs["Normal"])
mat["jolteon_shader"] = "coat=0.8; metallic=0.2"
_, paint, _ = sphere("Layered paint", 2.2)
tree = paint.node_tree
group = bpy.data.node_groups.new("Paint finish", "ShaderNodeTree")
group.interface.new_socket(name="Blend", in_out="INPUT", socket_type="NodeSocketFloat")
group.interface.new_socket(name="Surface", in_out="OUTPUT", socket_type="NodeSocketShader")
group_input = group.nodes.new("NodeGroupInput")
group_output = group.nodes.new("NodeGroupOutput")
mix = group.nodes.new("ShaderNodeMixShader")
group.links.new(group_input.outputs["Blend"], mix.inputs[0])
for i, roughness in enumerate((0.2, 0.6)):
    glossy = group.nodes.new("ShaderNodeBsdfGlossy")
    glossy.inputs["Roughness"].default_value = roughness
    group.links.new(glossy.outputs[0], mix.inputs[i + 1])
group.links.new(mix.outputs[0], group_output.inputs["Surface"])
paint_group = tree.nodes.new("ShaderNodeGroup")
paint_group.node_tree = group
paint_group.inputs["Blend"].default_value = 0.25
tree.links.new(paint_group.outputs["Surface"], tree.get_output_node("CYCLES").inputs["Surface"])
bpy.ops.mesh.primitive_plane_add(size=10)
floor = bpy.context.object
floor.name = "Floor"
# A glossy and Ashikhmin velvet mix, like the floor in the legacy BMW scene.
finish = bpy.data.materials.new("Studio floor")
finish.use_nodes = True
floor.data.materials.append(finish)
tree = finish.node_tree
mix = tree.nodes.new("ShaderNodeMixShader")
velvet = tree.nodes.new("ShaderNodeBsdfSheen")
velvet.distribution = "ASHIKHMIN"
velvet.inputs["Color"].default_value = (0.1, 0.2, 0.3, 1)
glossy = tree.nodes.new("ShaderNodeBsdfGlossy")
glossy.inputs["Color"].default_value = (0.2, 0.4, 0.6, 1)
tree.links.new(glossy.outputs[0], mix.inputs[1])
tree.links.new(velvet.outputs[0], mix.inputs[2])
mix.inputs[0].default_value = 0.25
tree.links.new(mix.outputs[0], tree.get_output_node("CYCLES").inputs["Surface"])

bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, 4))
panel = bpy.context.object
panel.name = "Directional panel"
portal = bpy.data.materials.new("Backface emission")
portal.use_nodes = True
panel.data.materials.append(portal)
tree = portal.node_tree
mix = tree.nodes.new("ShaderNodeMixShader")
tree.links.new(tree.nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"], mix.inputs[0])
tree.links.new(tree.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
emission = tree.nodes.new("ShaderNodeEmission")
emission.inputs["Strength"].default_value = 3
separate = tree.nodes.new("ShaderNodeSeparateXYZ")
tree.links.new(tree.nodes.new("ShaderNodeNewGeometry").outputs["Incoming"], separate.inputs[0])
tree.links.new(separate.outputs["X"], emission.inputs["Color"])
tree.links.new(emission.outputs[0], mix.inputs[2])
tree.links.new(mix.outputs[0], tree.get_output_node("CYCLES").inputs["Surface"])
# A posed slat casts no shadow, while its warm point lamp uses quadratic falloff.
bpy.ops.mesh.primitive_cube_add(size=0.25, location=(0, 3, 1))
slat = bpy.context.object
slat.name = "Posed slat"
slat.visible_shadow = False
bpy.ops.object.armature_add(location=slat.location)
rig = bpy.context.object
bone = rig.data.bones[0]
group = slat.vertex_groups.new(name=bone.name)
group.add(list(range(len(slat.data.vertices))), 1, "REPLACE")
modifier = slat.modifiers.new("Pose", "ARMATURE")
modifier.object = rig
rig.pose.bones[bone.name].location.x = 0.75
bpy.ops.object.light_add(type="POINT", location=(0, 3, 2))
lamp = bpy.context.object.data
lamp.name = "Warm lamp"
lamp.energy = 3
lamp.shadow_soft_size = 0.125
lamp.use_nodes = True
emitter = lamp.node_tree.nodes.get("Emission")
falloff = lamp.node_tree.nodes.new("ShaderNodeLightFalloff")
falloff.inputs["Strength"].default_value = 7
falloff.inputs["Smooth"].default_value = 0.5
lamp.node_tree.links.new(falloff.outputs["Quadratic"], emitter.inputs["Strength"])
temp = lamp.node_tree.nodes.new("ShaderNodeBlackbody")
temp.inputs["Temperature"].default_value = 5000
lamp.node_tree.links.new(temp.outputs["Color"], emitter.inputs["Color"])
scene.cycles.max_bounces = 0
scene.cycles.sample_clamp_direct = 4
scene.view_settings.view_transform = "Filmic"
bpy.ops.object.camera_add(location=(0, -5, 1.5))
cam = bpy.context.object
cam.rotation_euler = (Vector((0, 0, 0.7)) - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.lens = 45
cam.data.dof.use_dof = True
cam.data.dof.aperture_fstop = 1.4
cam.data.dof.aperture_blades = 3
cam.data.dof.aperture_rotation = 0.25
cam.data.dof.aperture_ratio = 1.5
cam.data.dof.focus_object = glass
scene.camera = cam
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
