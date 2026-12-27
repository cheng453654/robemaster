# YOLO 模型文件

| 文件 | 说明 | 来源 |
|---|---|---|
| `openvino_best/best.xml` + `best.bin` | OpenVINO 关键点模型（pillar 4 角点 + 环心），PnP 与 ROI 检测使用 | `BIT_RM_eng_vision/src/assets/models/openvino_best/` |
| `yolo_v10.12_best.pt` | 检测模型（YOLO v10.12），ROI 检测候选 | `RM26_engineer_exchange_model/yolo/v10.12/`，HF 镜像 `hkustenterprize/RM26_engineer_exchange_model` |

## 配置位置

`config/params.yaml`：

```yaml
yolo_detector:
  model_path: .../models/yolo/openvino_best/best.xml   # 或 yolo_v10.12_best.pt
  class_name: pillar
pose_pnp:
  model_path: .../models/yolo/openvino_best/best.xml
```

注：`yolo_v10.12_best.pt` 当前 ultralytics 版本加载失败（20.5 MB 文件完整，但格式不兼容），默认仍用 OpenVINO 模型。
