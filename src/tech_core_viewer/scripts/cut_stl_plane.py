#!/usr/bin/env python3
"""沿任意平面切掉 STL 的一部分，并把切口封上。

依赖：trimesh、shapely、mapbox-earcut
    conda activate foundationpose_ros
    pip install shapely mapbox-earcut

示例：
    # 保留 z >= 1150 的部分
    python cut_stl_plane.py ../meshes/part4.STL --axis z --at 1150 --keep positive

    # 保留 z <= 1150 的部分
    python cut_stl_plane.py ../meshes/part4.STL --axis z --at 1150 --keep negative

    # 任意平面：保留法线正方向一侧
    python cut_stl_plane.py ../meshes/part4.STL \
        --origin 0,0,1150 --normal 0,0,1 --keep positive

默认输出到原文件旁边，名字加 _cut 后缀，不会覆盖原文件。
"""

import argparse
import os
import sys

import numpy as np
import trimesh


def parse_vec(text, name):
    vals = [float(v) for v in text.split(",")]
    if len(vals) != 3:
        raise argparse.ArgumentTypeError(f"{name} 需要 3 个数，例如 0,0,1")
    return np.array(vals, dtype=np.float64)


def load_mesh(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    obj = trimesh.load(path, force="mesh")
    if isinstance(obj, trimesh.Scene):
        # 一般 STL 不会走到这里；场景的话合并成一个网格
        meshes = list(obj.geometry.values())
        if not meshes:
            raise ValueError("场景里没有网格")
        obj = trimesh.util.concatenate(meshes)
    return obj


def make_plane(args):
    if args.axis and args.at is not None:
        idx = {"x": 0, "y": 1, "z": 2}[args.axis]
        origin = np.zeros(3)
        origin[idx] = args.at
        normal = np.zeros(3)
        normal[idx] = 1.0
    elif args.origin is not None and args.normal is not None:
        origin = parse_vec(args.origin, "--origin")
        normal = parse_vec(args.normal, "--normal")
        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            raise ValueError("--normal 不能是零向量")
        normal = normal / norm
    else:
        raise ValueError("请用 --axis/--at，或者 --origin/--normal 指定平面")

    # slice_plane 保留法线正方向一侧
    if args.keep == "negative":
        normal = -normal
    return origin, normal


def main():
    p = argparse.ArgumentParser(description="沿平面切割 STL 并封口")
    p.add_argument("input", help="输入 STL 路径")
    p.add_argument("--output", default=None,
                   help="输出路径，默认 <输入名>_cut.STL")
    p.add_argument("--axis", choices=["x", "y", "z"], default=None,
                   help="用坐标轴定义平面，例如 z")
    p.add_argument("--at", type=float, default=None,
                   help="配合 --axis，平面在该轴上的坐标")
    p.add_argument("--origin", default=None,
                   help="平面上一点 x,y,z")
    p.add_argument("--normal", default=None,
                   help="平面法线 nx,ny,nz，会自动归一化")
    p.add_argument("--keep", choices=["positive", "negative"], default="positive",
                   help="保留法线正方向还是反方向一侧，默认 positive")
    p.add_argument("--no-cap", action="store_true",
                   help="不封口（默认会三角化切口并封上）")
    p.add_argument("--overwrite", action="store_true",
                   help="允许输出路径和输入相同（会先备份 .bak）")
    args = p.parse_args()

    if not args.overwrite and args.output and \
            os.path.abspath(args.output) == os.path.abspath(args.input):
        raise SystemExit("输出路径和输入相同；请换一个 --output，或加 --overwrite")

    mesh = load_mesh(args.input)
    origin, normal = make_plane(args)

    print(f"[cut] 输入: {args.input}")
    print(f"[cut]   顶点 {len(mesh.vertices)}  面 {len(mesh.faces)}  "
          f"bounds {np.round(mesh.bounds, 3).tolist()}  "
          f"watertight={mesh.is_watertight}")
    print(f"[cut] 平面: origin={origin.tolist()}  normal={normal.tolist()}  "
          f"keep={args.keep}  cap={not args.no_cap}")

    try:
        result = mesh.slice_plane(origin, normal, cap=not args.no_cap)
    except ValueError as exc:
        if "triangulation engine" in str(exc):
            raise SystemExit(
                "缺少三角化引擎，请安装：\n"
                "  pip install shapely mapbox-earcut"
            )
        raise

    if result is None or len(result.faces) == 0:
        raise SystemExit("切完之后没有剩下任何面，检查平面位置或 --keep 方向")

    if args.output:
        out = args.output
    else:
        root, ext = os.path.splitext(args.input)
        out = f"{root}_cut{ext or '.STL'}"

    if os.path.exists(out) and os.path.abspath(out) != os.path.abspath(args.input):
        print(f"[cut] 注意: 将覆盖已有输出 {out}")
    if os.path.abspath(out) == os.path.abspath(args.input):
        backup = args.input + ".bak"
        print(f"[cut] 备份原文件到 {backup}")
        import shutil
        shutil.copy2(args.input, backup)

    result.export(out)
    print(f"[cut] 输出: {out}")
    print(f"[cut]   顶点 {len(result.vertices)}  面 {len(result.faces)}  "
          f"bounds {np.round(result.bounds, 3).tolist()}  "
          f"watertight={result.is_watertight}")
    if not result.is_watertight:
        print("[cut] ⚠ 结果不是水密网格；如果要做 collision/布尔，建议在 Blender 里修补")
    if not args.no_cap:
        print("[cut] 切口已封口（cap=True）")


if __name__ == "__main__":
    sys.exit(main())
