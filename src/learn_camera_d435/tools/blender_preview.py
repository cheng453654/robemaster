#!/usr/bin/env python3
"""用 Blender 预览 MARK 灯窗：自发光 + 光晕（Bloom）。

贴图里的彩色灯窗接到 Principled BSDF 的 Emission，黑色机身不发光；
EEVEE 的 Bloom 在灯窗周围产生柔和光晕。

用法（GUI，自动切到相机视角的 Rendered 模式）：
    blender -P tools/blender_preview.py -- \
        --mesh models/blue/energy_unit_textured.obj

用法（无界面渲染）：
    blender -b -P tools/blender_preview.py -- \
        --mesh models/blue/energy_unit_textured.obj \
        --out /tmp/mark_glow.png --emission 1.65 --bloom 0.07

参数：
    --mesh       OBJ 路径（MTL/PNG 必须同目录）
    --out        渲染输出 PNG；不填则只打开 GUI
    --emission   自发光强度（默认 1.65，越大越亮/越白）
    --bloom      Bloom 强度（默认 0.07）
    --res        分辨率 WxH（默认 900x700）
"""

import argparse
import math
import os
import sys

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--emission", type=float, default=1.65)
    ap.add_argument("--bloom", type=float, default=0.07)
    ap.add_argument("--res", default="900x700")
    return ap.parse_args(argv)


def main():
    args = parse_args()

    # 干净场景
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # 导入 OBJ
    bpy.ops.import_scene.obj(filepath=args.mesh)
    meshes = [o for o in scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"没有导入到网格: {args.mesh}")
    obj = max(meshes, key=lambda o: len(o.data.polygons))

    # ---------- 材质：灯窗自发光 ----------
    if not obj.data.materials:
        obj.data.materials.append(bpy.data.materials.new("part4_mark"))
    mat = obj.data.materials[0]
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if out is None:
            out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
    if tex is None:
        img_path = os.path.join(os.path.dirname(os.path.abspath(args.mesh)),
                                "part4_mark.png")
        if not os.path.exists(img_path):
            raise RuntimeError(f"找不到贴图: {img_path}")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(img_path, check_existing=True)

    # 黑色机身 + 贴图驱动自发光颜色
    bsdf.inputs["Base Color"].default_value = (0.008, 0.008, 0.010, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.35
    for name in ("Specular", "Specular IOR Level"):
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = 0.3
    for link in list(nt.links):
        if link.to_socket == bsdf.inputs["Base Color"]:
            nt.links.remove(link)
    emission_socket = bsdf.inputs.get("Emission") or bsdf.inputs.get(
        "Emission Color")
    if emission_socket is None:
        raise RuntimeError("当前 Blender 版本没有 Emission 输入")
    nt.links.new(tex.outputs["Color"], emission_socket)
    strength = bsdf.inputs.get("Emission Strength")
    if strength is not None:
        strength.default_value = args.emission

    # ---------- 世界：接近纯黑 ----------
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.002, 0.002, 0.003, 1.0)
    bg.inputs["Strength"].default_value = 0.15

    # ---------- 相机：按包围盒取 3/4 俯视 ----------
    coords = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    center = sum(coords, Vector()) / 8.0
    radius = max((c - center).length for c in coords)
    direction = Vector((0.55, -0.75, 0.75)).normalized()

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 55.0
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    cam.location = center + direction * radius * 3.4
    cam.rotation_euler = (center - cam.location).to_track_quat(
        "-Z", "Y").to_euler()
    scene.camera = cam

    # ---------- 补光：让黑色机身边缘可见 ----------
    def add_area(name, loc, energy, size):
        data = bpy.data.lights.new(name, "AREA")
        data.energy = energy
        data.size = size
        light = bpy.data.objects.new(name, data)
        scene.collection.objects.link(light)
        light.location = center + Vector(loc) * radius * 3.0
        light.rotation_euler = (center - light.location).to_track_quat(
            "-Z", "Y").to_euler()

    add_area("key", (0.5, -0.8, 1.0), 6.0, radius * 2.0)
    add_area("rim", (-0.8, 0.2, 0.4), 3.0, radius * 2.0)

    # ---------- 渲染：EEVEE + Bloom ----------
    scene.render.engine = "BLENDER_EEVEE"
    eevee = scene.eevee
    if hasattr(eevee, "use_bloom"):
        eevee.use_bloom = True
        eevee.bloom_intensity = args.bloom
        eevee.bloom_radius = 7.0
        eevee.bloom_threshold = 0.8
    scene.view_settings.view_transform = "Standard"
    w, h = (int(v) for v in args.res.lower().split("x"))
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    if args.out:
        scene.render.filepath = os.path.abspath(args.out)
        bpy.ops.render.render(write_still=True)
        print(f"[blender_preview] 已渲染: {scene.render.filepath}")
        return

    # GUI：切到相机视角的 Rendered 模式（EEVEE 实时光晕）
    if not bpy.app.background:
        def _setup_view():
            for area in bpy.context.screen.areas:
                if area.type != "VIEW_3D":
                    continue
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "RENDERED"
                        space.overlay.show_overlays = False
                        space.region_3d.view_perspective = "CAMERA"
            return None

        bpy.app.timers.register(_setup_view, first_interval=0.5)
        print("[blender_preview] 已打开 GUI；可用鼠标旋转视角，"
              "F12 渲染")


if __name__ == "__main__":
    main()
