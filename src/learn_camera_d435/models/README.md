# 能量单元（装配柱）模型文件说明

本目录存放检测链路用到的全部几何、贴图与模型文件。

## 目录结构

```
models/
├── energy_unit.obj                 纯几何 mesh（9540 顶点 / 3180 面）
├── energy_unit_textured.obj        带灯窗贴图的 mesh（9604 顶点 / 3232 面）
├── material.mtl                    贴图材质引用
├── part4_mark.png                  红队灯窗贴图（2048×2048）
├── blue/                           蓝队版本（textured.obj + mtl + png）
├── cad/                            原始 CAD STL（三个文件）
├── yolo/                           YOLO / OpenVINO 权重
└── energy_unit_body.yaml           M3T Body 配置
```

## 坐标系与尺寸

- 整体尺寸 **100 × 109 × 117 mm**（x × y × z）
- 柱子沿 **z 轴**（z=0 为底板下表面，z=117 为柱顶）
- 底板在 z ∈ [0, 17] mm
- **灯窗面在 z = 17 mm**（底板顶面），贴图投影到该平面
- M3T 用的 `Body` 以该 mesh 的坐标系为准；与 PnP 的物体系（Z 沿柱轴、原点在连接处）差一个 17 mm 平移和一个 90° 整数倍的 yaw

## 建模与贴图生成

1. **CAD → mesh**：`cad/` 下三个 STL 合并、缩放得到 `energy_unit.obj`（见 `cad/README.md`）
2. **灯窗提取**：`tools/make_mark_from_cad.py` 从 mesh 的 z≈17 mm 顶面提取开孔轮廓，
   把通孔补成平面，按轮廓生成 2048² 的贴图（红/蓝两色），输出
   `energy_unit_textured.obj` + `material.mtl` + `part4_mark.png`
3. 贴图 UV：`u = 0.5 + x_mm/150`、`v = 0.5 + y_mm/150`（UV_SPAN = 150 mm），
   因此贴图像素坐标与 mesh 的 (x, y) 存在线性对应，代码里用它把灯窗亮点还原成 3D 点

重新生成整套贴图：

```bash
python3 tools/make_mark_from_cad.py \
  --mesh models/energy_unit.obj \
  --out  models/energy_unit_textured.obj

# 蓝队
python3 tools/make_mark_from_cad.py \
  --mesh models/energy_unit.obj \
  --out  models/blue/energy_unit_textured.obj --color blue
```

## YOLO / OpenVINO 权重

见 [yolo/README.md](yolo/README.md)。简要：

| 文件 | 用途 |
|---|---|
| `yolo/openvino_best/best.xml` + `best.bin` | 关键点模型（pillar 4 角点 + 环心），PnP 解算用 |
| `yolo/yolo_v10.12_best.pt` | ROI 检测候选模型（当前 ultralytics 版本加载失败，存档） |

## M3T 相关

`energy_unit_body.yaml` 是 M3T 的 `Body` 配置（geometry 路径、单位、body_id）。
M3T 还需要两个生成模型，**不随仓库分发**（体积太大）：

| 文件 | 生成参数 | 大小 |
|---|---|---|
| `energy_unit_region.bin` | `region_model_points=2000` | ~743 MB |
| `energy_unit_depth.bin` | `depth_model_points=2000` | ~704 MB |

首次运行 M3T 时在 `model_dir` 下自动生成（约 1–3 分钟）。

## 已知问题

- CAD 贴图里**三个小方窗的位置与实物不一致**（L 图案对得上、方窗角对不上），
  导致基于贴图的分支判定在部分视角下偏差 90°；已通过方窗形状检测 + 象限规则绕过
- 贴图 UV 与物体系之间差一个 90° 整数倍偏置，由 `mesh_yaw_offset_deg` 参数补偿
