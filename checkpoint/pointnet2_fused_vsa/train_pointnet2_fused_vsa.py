"""训练：Anchor 归一化输入 + 24 点 max/注意力双路融合。

对照 train_pointnet2_knn_vsa_relative_norm.py：数据、FPS/KNN、局部输入、
共享 MLP、最终全局 max、VSA 编码和训练超参数相同。每层局部汇总改为
(1-gate)*max + gate*attention，gate=sigmoid(可学习标量)，初值为 0.5。
检查点和 TensorBoard 使用独立目录，并记录三层的注意力融合权重。
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import provider_data

# VSA encoding and metrics are provided by the local project modules.
import vsa
from metrics import (
    compute_ellipse_iou,
    compute_gaussian_iou,
    p_acc,
    px_euclidean_ab,
    px_euclidean_angle,
    px_euclidean_dist,
)

from models.pointnet2_knn_vsa_relative_norm_fused_pool import PointNet2SSGKNNVSARelativeNormFusedPool

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser("KNN PointNet++ INI30 VSA anchor normalization plus max-attention fusion")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--use_cpu", action="store_true")
    parser.add_argument("--train_h5_path", default="/home/disks/sdb/guohaoran/EventMamba/data/ini30v2/train.h5")
    parser.add_argument("--test_h5_path", default="/home/disks/sdb/guohaoran/EventMamba/data/ini30v2/test.h5")
    parser.add_argument("--save_path", default=str(PROJECT_ROOT / "checkpoint/pointnet2_knn_vsa_relative_norm_fused_pool"))
    parser.add_argument("--tensorboard_path", default=str(PROJECT_ROOT / "tensorboard_log/pointnet2_knn_vsa_relative_norm_fused_pool"))
    parser.add_argument("--matrix_A_path", default="")
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--epoch", type=int, default=450)
    parser.add_argument("--num_point", type=int, default=1024)
    parser.add_argument("--candidate_pool_size", type=int, default=4096)
    parser.add_argument("--sampling_seed", type=int, default=2026)
    parser.add_argument("--pool_seed", type=int, default=12026)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--sensor_width", type=int, default=512)
    parser.add_argument("--sensor_height", type=int, default=512)
    parser.add_argument("--spatial_factor", type=float, default=0.125)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=0.05)
    parser.add_argument("--vsa_mode", choices=["basic", "complete"], default="basic")
    return parser.parse_args()


def decode_vsa(prediction, matrix_A, mode):
    real, imag = torch.chunk(prediction, chunks=2, dim=1)
    return vsa.Decode_VSA(torch.complex(real, imag), matrix_A, isELL=True, mode=mode)


def _new_totals():
    return {
        "p_correct": {p: 0.0 for p in (3, 5, 10, 15)},
        "pixel_error": 0.0,
        "a_error": 0.0,
        "b_error": 0.0,
        "angle_error": 0.0,
        "iou": 0.0,
        "iou_acc50": 0.0,
        "iou_acc75": 0.0,
        "gaussian_iou": 0.0,
        "n_samples": 0,
    }


def _evaluate(output, label, args, totals):
    width_scale = args.sensor_width * args.spatial_factor
    height_scale = args.sensor_height * args.spatial_factor
    p_correct, batch_size = p_acc(
        label[:, :2], output[:, :2],
        width_scale=width_scale, height_scale=height_scale,
        pixel_tolerances=[3, 5, 10, 15],
    )
    pixel_error, _ = px_euclidean_dist(
        label[:, :2], output[:, :2],
        width_scale=width_scale, height_scale=height_scale,
    )
    a_error, b_error, _ = px_euclidean_ab(
        label[:, 2:4], output[:, 2:4],
        width_scale=width_scale, height_scale=height_scale,
    )
    angle_error, _ = px_euclidean_angle(label[:, 4], output[:, 4])
    ellipse_iou = compute_ellipse_iou(
        output, label, args.sensor_height, args.sensor_width, reduction="none",
    )
    gaussian_iou = compute_gaussian_iou(
        output, label, args.sensor_height, args.sensor_width, reduction="none",
    )
    for tol in totals["p_correct"]:
        totals["p_correct"][tol] += p_correct[f"p{tol}"].item()
    totals["pixel_error"] += pixel_error.item()
    totals["a_error"] += a_error.item()
    totals["b_error"] += b_error.item()
    totals["angle_error"] += angle_error.item()
    totals["iou"] += ellipse_iou.sum().item()
    totals["iou_acc50"] += (ellipse_iou > 0.5).sum().item()
    totals["iou_acc75"] += (ellipse_iou > 0.75).sum().item()
    totals["gaussian_iou"] += gaussian_iou.sum().item()
    totals["n_samples"] += batch_size


def _finalize(total_loss, totals, n_batches):
    n = totals["n_samples"]
    return {
        "loss": total_loss / n_batches,
        "p3": totals["p_correct"][3] / n,
        "p5": totals["p_correct"][5] / n,
        "p10": totals["p_correct"][10] / n,
        "p15": totals["p_correct"][15] / n,
        "pixel_error": totals["pixel_error"] / n,
        "a_error": totals["a_error"] / n,
        "b_error": totals["b_error"] / n,
        "angle_error": totals["angle_error"] / n,
        "iou": totals["iou"] / n,
        "iou_acc50": totals["iou_acc50"] / n,
        "iou_acc75": totals["iou_acc75"] / n,
        "gaussian_iou": totals["gaussian_iou"] / n,
    }


def train(model, loader, criterion, matrix_A, device, args, optimizer):
    model.train()
    totals = _new_totals()
    total_loss = 0.0

    for points, label in loader:
        points = points.to(device).permute(0, 2, 1).contiguous()
        label = label.to(device)

        target_vsa = vsa.Encode_VSA(label, matrix_A, isELL=True, mode=args.vsa_mode)
        target = torch.cat([target_vsa.real, target_vsa.imag], dim=1)

        optimizer.zero_grad()
        prediction, _ = model(points)
        loss = criterion(prediction, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        optimizer.step()

        total_loss += loss.item()
        output = decode_vsa(prediction.detach(), matrix_A, args.vsa_mode)
        _evaluate(output, label, args, totals)

    return _finalize(total_loss, totals, len(loader))


def validate(model, loader, criterion, matrix_A, device, args):
    model.eval()
    totals = _new_totals()
    total_loss = 0.0

    with torch.no_grad():
        for points, label in loader:
            points = points.to(device).permute(0, 2, 1).contiguous()
            label = label.to(device)

            target_vsa = vsa.Encode_VSA(label, matrix_A, isELL=True, mode=args.vsa_mode)
            target = torch.cat([target_vsa.real, target_vsa.imag], dim=1)

            prediction, _ = model(points)
            loss = criterion(prediction, target)

            total_loss += loss.item()
            output = decode_vsa(prediction, matrix_A, args.vsa_mode)
            _evaluate(output, label, args, totals)

    return _finalize(total_loss, totals, len(loader))


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device(
        "cpu" if args.use_cpu or not torch.cuda.is_available() else "cuda"
    )

    train_dataset = provider_data.INI30CachedEpochResampleDataset(
        h5_path=args.train_h5_path,
        sample_size=args.num_point,
        candidate_pool_size=args.candidate_pool_size,
        training=True,
        seed=args.sampling_seed,
        pool_seed=args.pool_seed,
        time_scale=0.1,
        min_events=args.num_point,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )

    test_dataset = provider_data.INI30CachedEpochResampleDataset(
        h5_path=args.test_h5_path,
        sample_size=args.num_point,
        candidate_pool_size=args.num_point,
        training=False,
        seed=args.sampling_seed,
        pool_seed=args.pool_seed,
        time_scale=0.1,
        min_events=args.num_point,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    model = PointNet2SSGKNNVSARelativeNormFusedPool(output_dim=1024).to(device)
    criterion = torch.nn.SmoothL1Loss()

    if args.matrix_A_path:
        matrix_A = torch.load(args.matrix_A_path, map_location=device)
        matrix_source = "file"
    else:
        matrix_A = vsa.construct_matrix_A(
            2, 512, alpha=vsa.DEFAULT_MATRIX_ALPHA, seed=vsa.DEFAULT_MATRIX_SEED
        ).to(device)
        matrix_source = "generated"

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[100, 300], gamma=0.1
    )

    save_dir = Path(args.save_path)
    save_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        **vars(args),
        "model": type(model).__name__,
        "experiment": {
            "local_grouping": "eventmamba_anchor_features",
            "normalization_stages": ["sa1", "sa2", "sa3"],
            "normalized_feature_channels": [3, 64, 128],
            "changed_component": "24_point_max_attention_fusion",
            "attention_gate_initial_value": 0.5,
            "extra_center_xyz_stages": [],
            "local_pooling": "learned_scalar_max_attention_fusion",
        },
        "optimizer": "AdamW",
        "scheduler": {"name": "MultiStepLR", "milestones": [100, 300], "gamma": 0.1},
        "loss": type(criterion).__name__,
        "dataset_time_scale": 0.1,
        "encoding": {
            "name": "vsa.Encode_VSA",
            "mode": args.vsa_mode,
            "isELL": True,
            "bessel_scale": vsa.BESSEL_SCALE,
            "complex_dim": matrix_A.shape[1],
            "matrix_source": matrix_source,
            "matrix_A_path": str(Path(args.matrix_A_path).resolve()) if args.matrix_A_path else None,
            "matrix_alpha": vsa.DEFAULT_MATRIX_ALPHA if matrix_source == "generated" else None,
            "matrix_seed": vsa.DEFAULT_MATRIX_SEED if matrix_source == "generated" else None,
            "matrix_row_variance": matrix_A[0].var(unbiased=False).item(),
            "saved_matrix": str(save_dir / "matrix_A.pt"),
        },
    }
    with open(save_dir / "args.json", "w") as f:
        json.dump(run_config, f, indent=2)
    shutil.copy2(__file__, save_dir / Path(__file__).name)
    torch.save(matrix_A, save_dir / "matrix_A.pt")
    writer = SummaryWriter(args.tensorboard_path)
    writer.add_text("Run/config", "```json\n" + json.dumps(run_config, indent=2) + "\n```", 0)

    best_p3 = 0.0
    best_iou = 0.0

    for epoch in range(args.epoch):
        train_dataset.set_epoch(epoch)
        writer.add_scalar("Train/learning_rate", optimizer.param_groups[0]["lr"], epoch)
        train_metrics = train(
            model, train_loader, criterion, matrix_A, device, args, optimizer
        )
        val_metrics = validate(
            model, test_loader, criterion, matrix_A, device, args
        )
        scheduler.step()

        for name, value in train_metrics.items():
            writer.add_scalar(f"Train/{name}", value, epoch)
        for name, value in val_metrics.items():
            writer.add_scalar(f"Val/{name}", value, epoch)
        for stage_name in ("sa1", "sa2", "sa3"):
            gate = torch.sigmoid(getattr(model, stage_name).fusion_logit).item()
            writer.add_scalar(f"Fusion/{stage_name}_attention_weight", gate, epoch)

        if val_metrics["p3"] > best_p3:
            best_p3 = val_metrics["p3"]
            torch.save(model.state_dict(), save_dir / "P3best_checkpoint.pth")
        if val_metrics["iou"] > best_iou:
            best_iou = val_metrics["iou"]
            torch.save(model.state_dict(), save_dir / "IOUbest_checkpoint.pth")

        torch.save(model.state_dict(), save_dir / "last_checkpoint.pth")
        print(
            f"Epoch {epoch + 1:03d}/{args.epoch} "
            f"train_loss={train_metrics['loss']:.6f} "
            f"val_loss={val_metrics['loss']:.6f} "
            f"val_p3={val_metrics['p3']:.4f} "
            f"val_p5={val_metrics['p5']:.4f} "
            f"val_p10={val_metrics['p10']:.4f} "
            f"val_p15={val_metrics['p15']:.4f} "
            f"val_pixel_error={val_metrics['pixel_error']:.4f} "
            f"val_iou={val_metrics['iou']:.4f} "
            f"val_iou_acc50={val_metrics['iou_acc50']:.4f} "
            f"val_iou_acc75={val_metrics['iou_acc75']:.4f} "
            f"val_gaussian_iou={val_metrics['gaussian_iou']:.4f}"
        )

    writer.close()


if __name__ == "__main__":
    main(parse_args())
