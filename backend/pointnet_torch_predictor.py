"""Load Pointnet-eye checkpoints using their saved architecture and encoding."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from backend.ellipse_decoder import EllipseVsaDecoder
from backend.model_contract import EVENT_SHAPE, MODEL_INPUT_SHAPE
from backend.pointnet_specs import MODELS

ARCHITECTURES = {entry[1]: entry[0] for entry in MODELS.values()}


class PointNetTorchEllipsePredictor:
    def __init__(self, weights_path, device):
        path = Path(weights_path)
        args_path = path.parent / "args.json"
        if not args_path.is_file():
            raise ValueError("Old ellipse checkpoint removed; select a Pointnet-eye checkpoint with args.json")
        args = json.loads(args_path.read_text(encoding="utf-8"))
        class_name = args.get("model")
        if class_name not in ARCHITECTURES:
            raise ValueError(f"Unsupported Pointnet-eye architecture: {class_name}")
        if args.get("num_point") != 1024 or args.get("dataset_time_scale") != 0.1:
            raise ValueError("Pointnet-eye checkpoint input normalization is incompatible")
        self.device = device
        cls = getattr(importlib.import_module("backend.models.pointnet." + ARCHITECTURES[class_name]), class_name)
        self.model = cls().to(device).eval()
        state = torch.load(str(path), map_location=device, weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.encoding = args.get("encoding")
        self.matrix = None
        self.decoder = None
        if self.encoding:
            self.matrix = torch.load(str(path.parent / "matrix_A.pt"), map_location="cpu", weights_only=True).numpy()
            self.decoder = EllipseVsaDecoder(
                self.matrix, bessel_scale=self.encoding["bessel_scale"],
                mode=self.encoding["mode"],
            )
            self.decoder.decode(np.zeros((1, 1024), np.float32))
        with torch.inference_mode():
            self.model(torch.zeros(*MODEL_INPUT_SHAPE, device=device))
        self.load_message = f"Pointnet-eye ellipse model loaded: {class_name}; {path}"

    def predict(self, event_data):
        events = np.asarray(event_data, dtype=np.float32)
        if events.shape != EVENT_SHAPE or not np.isfinite(events).all():
            raise ValueError(f"Pointnet-eye requires finite events with shape {EVENT_SHAPE}")
        with torch.inference_mode():
            output = self.model(torch.from_numpy(np.ascontiguousarray(events.T[None])).to(self.device))[0].cpu().numpy()
        if self.decoder is not None:
            output = self.decoder.decode(output)
        values = output.reshape(-1)
        if values.shape != (5,) or not np.isfinite(values).all():
            raise ValueError("Invalid Pointnet-eye ellipse output")
        return values.tolist()
