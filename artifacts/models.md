# 模型对应表

模型脚本、ONNX 和权重使用同一个基础名称。界面显示实际文件名（含 .onnx 或 .pth 后缀），模型列表按文件名排列。

| 统一名称 | 结构 | 模型脚本 | ONNX | 权重 | 训练快照 |
| --- | --- | --- | --- | --- | --- |
| eventmamba_center | EventMamba 中心点 | [eventmamba_center.py](../backend/models/eventmamba_center.py) | [eventmamba_center.onnx](eventmamba_center.onnx) | [eventmamba_center.pth](../checkpoint/eventmamba_center/eventmamba_center.pth) | 原中心点模型 |
| pointnet_direct | PointNet 直接回归 | [pointnet_direct.py](../backend/models/pointnet/pointnet_direct.py) | [pointnet_direct.onnx](pointnet_direct.onnx) | [pointnet_direct.pth](../checkpoint/pointnet_direct/pointnet_direct.pth) | [train_pointnet_direct.py](../checkpoint/pointnet_direct/train_pointnet_direct.py) |
| pointnet_vsa | PointNet VSA Basic | [pointnet_vsa.py](../backend/models/pointnet/pointnet_vsa.py) | [pointnet_vsa.onnx](pointnet_vsa.onnx) | [pointnet_vsa.pth](../checkpoint/pointnet_vsa/pointnet_vsa.pth) | [train_pointnet_vsa.py](../checkpoint/pointnet_vsa/train_pointnet_vsa.py) |
| pointnet2_ball_vsa | PointNet++ 球邻域 VSA Basic | [pointnet2_ball_vsa.py](../backend/models/pointnet/pointnet2_ball_vsa.py) | [pointnet2_ball_vsa.onnx](pointnet2_ball_vsa.onnx) | [pointnet2_ball_vsa.pth](../checkpoint/pointnet2_ball_vsa/pointnet2_ball_vsa.pth) | [train_pointnet2_ball_vsa.py](../checkpoint/pointnet2_ball_vsa/train_pointnet2_ball_vsa.py) |
| pointnet2_knn_direct | PointNet++ KNN 直接回归 | [pointnet2_knn_direct.py](../backend/models/pointnet/pointnet2_knn_direct.py) | [pointnet2_knn_direct.onnx](pointnet2_knn_direct.onnx) | [pointnet2_knn_direct.pth](../checkpoint/pointnet2_knn_direct/pointnet2_knn_direct.pth) | [train_pointnet2_knn_direct.py](../checkpoint/pointnet2_knn_direct/train_pointnet2_knn_direct.py) |
| pointnet2_knn_complete | PointNet++ KNN VSA Complete | [pointnet2_knn_complete.py](../backend/models/pointnet/pointnet2_knn_complete.py) | [pointnet2_knn_complete.onnx](pointnet2_knn_complete.onnx) | [pointnet2_knn_complete.pth](../checkpoint/pointnet2_knn_complete/pointnet2_knn_complete.pth) | [train_pointnet2_knn_complete.py](../checkpoint/pointnet2_knn_complete/train_pointnet2_knn_complete.py) |
| pointnet2_fused_vsa | PointNet++ Anchor + Fused VSA | [pointnet2_fused_vsa.py](../backend/models/pointnet/pointnet2_fused_vsa.py) | [pointnet2_fused_vsa.onnx](pointnet2_fused_vsa.onnx) | [pointnet2_fused_vsa.pth](../checkpoint/pointnet2_fused_vsa/pointnet2_fused_vsa.pth) | [train_pointnet2_fused_vsa.py](../checkpoint/pointnet2_fused_vsa/train_pointnet2_fused_vsa.py) |

## 原训练目录

新椭圆权重均来自 Pointnet-eye 的 `IOUbest_checkpoint.pth`，只是统一了部署文件名。

| 统一名称 | Pointnet-eye 原训练目录 |
| --- | --- |
| pointnet_direct | `pointnet_direct` |
| pointnet_vsa | `pointnet_vsa` |
| pointnet2_ball_vsa | `pointnet2_vsa` |
| pointnet2_knn_direct | `pointnet2_knn_direct` |
| pointnet2_knn_complete | `pointnet2_knn_vsa_complete` |
| pointnet2_fused_vsa | `pointnet2_knn_vsa_relative_norm_fused_pool` |

训练快照保留原始内容用于追溯；模型结构位于上表的模型脚本。共享实现以下划线开头。
ONNX 内保存权重 SHA-256、原训练目录、模型结构和 VSA 配置；机器可读对应关系见 [pointnet_models.json](pointnet_models.json)。
中心点权重来自原 `v2_new/P3best_checkpoint.pth`，仅调整了名称。
