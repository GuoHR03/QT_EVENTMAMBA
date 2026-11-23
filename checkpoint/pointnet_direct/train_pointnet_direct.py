"""Train pointnet to predict five ellipse parameters directly.

The angle loss follows EventMamba/new_experiment/train_ini30.py: compare
cos(2 theta) and sin(2 theta) instead of the raw periodic angle.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import provider_data
from metrics import (
    compute_ellipse_iou,
    compute_gaussian_iou,
    p_acc,
    px_euclidean_ab,
    px_euclidean_angle,
    px_euclidean_dist,
)
from models.pointnet_direct_baseline import PointNetDirectBaseline


PROJECT_ROOT = Path(__file__).resolve().parent

def parse_args():
    parser = argparse.ArgumentParser("INI30 direct ellipse regression")
    parser.add_argument("--gpu", default="3")
    parser.add_argument("--use_cpu", action="store_true")
    parser.add_argument("--train_h5_path", default="/home/disks/sdb/guohaoran/EventMamba/data/ini30v2/train.h5")
    parser.add_argument("--test_h5_path", default="/home/disks/sdb/guohaoran/EventMamba/data/ini30v2/test.h5")
    parser.add_argument("--save_path", default=None)
    parser.add_argument("--tensorboard_path", default=None)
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
    parser.add_argument("--transform_weight", type=float, default=1e-3,
                        help="PointNet feature-transform regularization weight")
    return parser.parse_args()


def trigonometric_loss(prediction, target):
    """SmoothL1 on [cx, cy, a, b, cos(2 theta), sin(2 theta)]."""
    pred_angle = 2 * prediction[:, 4]
    target_angle = 2 * target[:, 4]
    pred_values = torch.cat(
        [prediction[:, :4], torch.cos(pred_angle)[:, None], torch.sin(pred_angle)[:, None]],
        dim=1,
    )
    target_values = torch.cat(
        [target[:, :4], torch.cos(target_angle)[:, None], torch.sin(target_angle)[:, None]],
        dim=1,
    )
    return F.smooth_l1_loss(pred_values, target_values)


def transform_regularization(transform):
    channels = transform.size(1)
    identity = torch.eye(channels, device=transform.device, dtype=transform.dtype)[None]
    difference = torch.bmm(transform, transform.transpose(2, 1)) - identity
    return torch.linalg.matrix_norm(difference, ord="fro", dim=(-2, -1)).mean()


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
        label[:, :2], output[:, :2], width_scale=width_scale,
        height_scale=height_scale, pixel_tolerances=[3, 5, 10, 15],
    )
    pixel_error, _ = px_euclidean_dist(
        label[:, :2], output[:, :2], width_scale=width_scale,
        height_scale=height_scale,
    )
    a_error, b_error, _ = px_euclidean_ab(
        label[:, 2:4], output[:, 2:4], width_scale=width_scale,
        height_scale=height_scale,
    )
    angle_error, _ = px_euclidean_angle(label[:, 4], output[:, 4])
    ellipse_iou = compute_ellipse_iou(
        output, label, args.sensor_height, args.sensor_width, reduction="none",
    )
    gaussian_iou = compute_gaussian_iou(
        output, label, args.sensor_height, args.sensor_width, reduction="none",
    )
    for tolerance in totals["p_correct"]:
        totals["p_correct"][tolerance] += p_correct[f"p{tolerance}"].item()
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


def run_epoch(model, loader, device, args, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = _new_totals()
    total_loss = 0.0

    with torch.set_grad_enabled(training):
        for points, label in loader:
            points = points.to(device).permute(0, 2, 1).contiguous()
            label = label.to(device)
            if training:
                optimizer.zero_grad()
            prediction, feature_transform = model(points)
            loss = trigonometric_loss(prediction, label)
            if feature_transform is not None and args.transform_weight > 0:
                loss = loss + args.transform_weight * transform_regularization(feature_transform)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                optimizer.step()

            total_loss += loss.item()
            _evaluate(prediction.detach(), label, args, totals)

    return _finalize(total_loss, totals, len(loader))


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cpu" if args.use_cpu or not torch.cuda.is_available() else "cuda")
    run_name = "pointnet_direct"
    save_dir = Path(args.save_path or PROJECT_ROOT / "checkpoint" / run_name)
    tensorboard_dir = Path(args.tensorboard_path or PROJECT_ROOT / "tensorboard_log" / run_name)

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
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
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
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, drop_last=False,
    )

    model = PointNetDirectBaseline().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[100, 300], gamma=0.1,
    )

    save_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        **vars(args),
        "save_path": str(save_dir),
        "tensorboard_path": str(tensorboard_dir),
        "model": type(model).__name__,
        "target": "ellipse_parameters",
        "angle_loss": "SmoothL1 on cos(2*angle) and sin(2*angle)",
        "head_dropout": 0.5,
        "optimizer": "AdamW",
        "scheduler": {"name": "MultiStepLR", "milestones": [100, 300], "gamma": 0.1},
        "dataset_time_scale": 0.1,
    }
    with open(save_dir / "args.json", "w") as file:
        json.dump(run_config, file, indent=2)
    shutil.copy2(__file__, save_dir / Path(__file__).name)
    writer = SummaryWriter(str(tensorboard_dir))
    writer.add_text("Run/config", "```json\n" + json.dumps(run_config, indent=2) + "\n```", 0)
    best_p3 = -1.0
    best_iou = -1.0

    for epoch in range(args.epoch):
        train_dataset.set_epoch(epoch)
        writer.add_scalar("Train/learning_rate", optimizer.param_groups[0]["lr"], epoch)
        train_metrics = run_epoch(model, train_loader, device, args, optimizer)
        val_metrics = run_epoch(model, test_loader, device, args)
        scheduler.step()

        for name, value in train_metrics.items():
            writer.add_scalar(f"Train/{name}", value, epoch)
        for name, value in val_metrics.items():
            writer.add_scalar(f"Val/{name}", value, epoch)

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
