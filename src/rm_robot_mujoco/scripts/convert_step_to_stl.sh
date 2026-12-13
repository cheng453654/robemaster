#!/usr/bin/env bash
# 取矿站 STEP -> MuJoCo 可用的二进制 STL。
#
# 依赖：sudo apt install gmsh python3-gmsh
#
# 用法：
#   ./convert_step_to_stl.sh "取矿站(1).STEP" \
#       ../meshes/station/ore_station.stl
#
# 注意：
#   - STEP 单位是 mm，坐标还带着很大的装配偏移（原始坐标 x≈10681..14000）。
#   - MuJoCo 里用 scale="0.001 0.001 0.001" 把 mm 转成 m，再用
#     body 的 pos/quat 把工装摆到机器人前面。具体变换见
#     docs/ore_station.md 和 scripts/preview_ore_station.py。
#   - clmax/clmin 是 gmsh 的面网格尺寸（mm）。40/10 得到约 13.8 万三角面，
#     既能看清六个径向销，又不会超过 MuJoCo 的单 mesh 上限。
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "用法: $0 <输入.step> <输出.stl>" >&2
  exit 1
fi

step="$1"
out="$2"
mkdir -p "$(dirname "$out")"

gmsh "$step" -2 -format stl -bin -o "$out" -clmax 40 -clmin 10 -save_all
echo "wrote $out"
