import torch

from backend.model_assets import MODE_CENTER, validate_model_asset
from backend.model_contract import MODEL_INPUT_SHAPE


def inplace_relu(module):
    if "ReLU" in module.__class__.__name__:
        module.inplace = True


class BasePredictor:
    def __init__(self, weights_path, device):
        self.weights_path = weights_path
        self.device = device
        self.load_message = ""

    @staticmethod
    def extract_state_dict(checkpoint):
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    return checkpoint[key]
        return checkpoint

    def predict(self, event_data):
        raise NotImplementedError


class CenterPredictor(BasePredictor):
    def __init__(self, weights_path, device):
        validate_model_asset(MODE_CENTER, weights_path)
        super().__init__(weights_path, device)
        from backend.models.eventmamba_center import EventMamba as CenterEventMamba

        self.model = CenterEventMamba(num_classes=2).to(self.device)
        self._load_weights()

    def _load_weights(self):
        try:
            state_dict = torch.load(self.weights_path, map_location=self.device)
            self.model.load_state_dict(self.extract_state_dict(state_dict))
            self.load_message = f"成功加载中心点权重: {self.weights_path}"
        except Exception as exc:
            raise RuntimeError(f"中心点权重加载失败，请检查路径或文件: {exc}") from exc

        self.model.eval()
        self.model.apply(inplace_relu)
        dummy_input = torch.randn(*MODEL_INPUT_SHAPE, device=self.device).float()
        with torch.inference_mode():
            self.model(dummy_input)

    def predict(self, event_data):
        data_tensor = (
            torch.from_numpy(event_data)
            .unsqueeze(0)
            .permute(0, 2, 1)
            .to(self.device)
            .float()
        )
        with torch.inference_mode():
            output = self.model(data_tensor)
        return output.squeeze().cpu().numpy().tolist()


from backend.pointnet_torch_predictor import PointNetTorchEllipsePredictor as EllipsePredictor
