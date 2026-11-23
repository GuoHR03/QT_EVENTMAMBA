"""Canonical deployment names and their original Pointnet-eye provenance."""

# The public name is the module basename, ONNX basename, weight basename and UI label.
MODELS = {
    "pointnet_direct": ("pointnet_direct", "PointNetDirectBaseline", "PointNet 直接回归", False),
    "pointnet_vsa": ("pointnet_vsa", "PointNetVSABaseline", "PointNet VSA Basic", False),
    "pointnet2_ball_vsa": ("pointnet2_ball_vsa", "PointNet2SSGVSABaseline", "PointNet++ 球邻域 VSA Basic", True),
    "pointnet2_knn_direct": ("pointnet2_knn_direct", "PointNet2SSGKNNDirectBaseline", "PointNet++ KNN 直接回归", True),
    "pointnet2_knn_complete": ("pointnet2_knn_complete", "PointNet2SSGKNNVSABaseline", "PointNet++ KNN VSA Complete", True),
    "pointnet2_fused_vsa": ("pointnet2_fused_vsa", "PointNet2SSGKNNVSARelativeNormFusedPool", "PointNet++ Anchor + Fused VSA", True),
}

SOURCE_RUNS = {
    "pointnet_direct": "pointnet_direct",
    "pointnet_vsa": "pointnet_vsa",
    "pointnet2_ball_vsa": "pointnet2_vsa",
    "pointnet2_knn_direct": "pointnet2_knn_direct",
    "pointnet2_knn_complete": "pointnet2_knn_vsa_complete",
    "pointnet2_fused_vsa": "pointnet2_knn_vsa_relative_norm_fused_pool",
}

SOURCE_MODULES = {
    "pointnet_direct_baseline": "pointnet_direct",
    "pointnet_vsa_baseline": "pointnet_vsa",
    "pointnet2_vsa_baseline": "pointnet2_ball_vsa",
    "pointnet2_knn_direct_baseline": "pointnet2_knn_direct",
    "pointnet2_knn_vsa_baseline": "pointnet2_knn_complete",
    "pointnet2_knn_vsa_relative_norm_fused_pool": "pointnet2_fused_vsa",
    "pointnet_utils": "_pointnet_utils",
    "pointnet2_utils": "_pointnet2_utils",
    "pointnet2_knn_vsa_relative_norm": "_knn_anchor",
    "pointnet2_knn_vsa_relative_norm_attention_pool": "_knn_attention",
}


def catalog_entry(name):
    return {
        "id": name, "label": name, "description": MODELS[name][2], "mode": "ellipse",
        "path": f"artifacts/{name}.onnx",
        "script": f"backend/models/pointnet/{name}.py",
        "weights": f"checkpoint/{name}/{name}.pth",
        "training_script": f"checkpoint/{name}/train_{name}.py",
        "source_run": SOURCE_RUNS[name], "source_checkpoint": "IOUbest_checkpoint.pth",
    }
