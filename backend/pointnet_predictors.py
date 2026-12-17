"""Self-contained PointNet ONNX ellipse predictors for Windows deployments."""
import json
import logging
import time
from pathlib import Path

import numpy as np

from backend.ellipse_decoder import EllipseVsaDecoder
from backend.model_contract import EVENT_SHAPE, MODEL_INPUT_SHAPE, FPS_STAGE_COUNTS
from backend.pointnet_sampling import pointnet_fps_inputs
from backend.settings import performance_enabled

METADATA_KEY = "pointnet.deployment"
LOGGER = logging.getLogger(__name__)


def _can_retry_on_cpu(error, ort):
    """Input/model errors are independent of the execution device."""
    errors = getattr(getattr(ort, "capi", None), "onnxruntime_pybind11_state", None)
    model_errors = tuple(
        cls for name in ("InvalidArgument", "InvalidGraph", "InvalidProtobuf", "NoSuchFile")
        for cls in (getattr(errors, name, None),) if isinstance(cls, type)
    )
    return not isinstance(error, (ValueError, TypeError) + model_errors)


def validate_deployment(metadata):
    if metadata.get("schema_version") != 1 or metadata.get("mode") != "ellipse":
        raise ValueError("Unsupported PointNet deployment metadata")
    inputs = metadata.get("input", {})
    if inputs != {"shape": [1, 3, 1024], "channels": ["t", "x", "y"], "time_scale": 0.1, "spatial": "normalized"}:
        raise ValueError("Unsupported PointNet input normalization")
    if metadata.get("sampling") not in ("none", "pointnet-fps"):
        raise ValueError("Unsupported PointNet sampling contract")
    if metadata.get("output") == "direct":
        return 5
    if metadata.get("output") != "vsa":
        raise ValueError("Unsupported PointNet output representation")
    encoding = metadata.get("encoding", {})
    matrix = np.asarray(encoding.get("matrix"), dtype=np.float32)
    scale = encoding.get("bessel_scale", 0)
    if matrix.shape != (2, 512) or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedded PointNet matrix_A")
    if np.linalg.matrix_rank(matrix) != 2:
        raise ValueError("PointNet matrix_A must have rank two")
    if encoding.get("mode") not in ("basic", "complete") or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid PointNet encoding configuration")
    return 1024


class PointNetOnnxEllipsePredictor:
    mode_name = "ellipse"

    def __init__(self, model_path, matrix_path=None, custom_op_library=None, seed=7):
        import onnxruntime as ort

        self._timing = performance_enabled()
        self.model_path = str(Path(model_path).resolve())
        if not Path(self.model_path).is_file():
            raise FileNotFoundError(f"PointNet ONNX model not found: {self.model_path}")
        self.runtime_directories = []
        self.cpu_fallback_reason = None
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 1
        self._session_options = options
        self.session = self._create_session(ort)
        raw = self.session.get_modelmeta().custom_metadata_map.get(METADATA_KEY)
        if raw is None:
            raise ValueError("Old or unconfigured ellipse model removed; select a deployed PointNet ONNX model")
        self.metadata = json.loads(raw)
        output_size = validate_deployment(self.metadata)
        self.decoder = None
        if self.metadata["output"] == "vsa":
            encoding = self.metadata["encoding"]
            self.decoder = EllipseVsaDecoder(
                encoding["matrix"], bessel_scale=encoding["bessel_scale"],
                mode=encoding["mode"],
            )
        spec = {"events": (MODEL_INPUT_SHAPE, "tensor(float)")}
        if self.metadata["sampling"] == "pointnet-fps":
            spec.update({f"fps{i}": ((1, count), "tensor(int64)") for i, count in enumerate(FPS_STAGE_COUNTS)})
        actual = self.session.get_inputs()
        if len(actual) != len(spec) or {i.name for i in actual} != set(spec):
            raise ValueError("PointNet ONNX inputs disagree with deployment metadata")
        for item in actual:
            if (tuple(item.shape), item.type) != spec[item.name]:
                raise ValueError(f"Invalid PointNet ONNX input: {item.name}")
        outputs = self.session.get_outputs()
        if len(outputs) != 1 or tuple(outputs[0].shape) != (1, output_size) or outputs[0].type != "tensor(float)":
            raise ValueError("PointNet ONNX output disagrees with deployment metadata")
        self.rng = np.random.default_rng(seed)
        self.predict(np.zeros(EVENT_SHAPE, dtype=np.float32))
        self.load_message = (
            f"PointNet ellipse model loaded: {self.metadata['label']}\n"
            f"Model: {self.model_path}\nProvider: {self.session.get_providers()[0]}\n"
            f"Checkpoint: {self.metadata['checkpoint']}\n"
            f"Output: {self.metadata['output']}"
        )
        if self.metadata["output"] == "vsa":
            encoding = self.metadata["encoding"]
            self.load_message += f" ({encoding['mode']}, bessel_scale={encoding['bessel_scale']})"
        if self.cpu_fallback_reason:
            self.load_message += f"\nCUDA unavailable; using CPU: {self.cpu_fallback_reason}"

    def _create_session(self, ort):
        if "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                from backend.windows_onnx_runtime import prepare_windows_cuda_runtime

                self.runtime_directories = prepare_windows_cuda_runtime()
                session = ort.InferenceSession(
                    self.model_path, sess_options=self._session_options,
                    providers=[("CUDAExecutionProvider", {"use_tf32": "0"}),
                               "CPUExecutionProvider"],
                )
                # Own the retry so ORT cannot silently change providers and
                # discard the reason before execution_info reaches the UI.
                session.disable_fallback()
                if "CUDAExecutionProvider" not in session.get_providers():
                    self._report_cpu_fallback("CUDA provider could not be initialized")
                return session
            except Exception as exc:
                if not _can_retry_on_cpu(exc, ort):
                    raise
                self._report_cpu_fallback(exc)
        else:
            self._report_cpu_fallback("CUDAExecutionProvider is not available")
        return self._cpu_session(ort)

    @property
    def execution_info(self):
        return {
            "provider": self.session.get_providers()[0],
            "fallback_reason": (self.cpu_fallback_reason or "")[:2048],
        }

    def _cpu_session(self, ort):
        try:
            session = ort.InferenceSession(
                self.model_path, sess_options=self._session_options,
                providers=["CPUExecutionProvider"],
            )
            session.disable_fallback()
            return session
        except Exception as exc:
            if self.cpu_fallback_reason:
                raise RuntimeError(
                    f"CUDA failed ({self.cpu_fallback_reason}); CPU fallback failed: {exc}"
                ) from exc
            raise

    def _report_cpu_fallback(self, error):
        self.cpu_fallback_reason = str(error)
        LOGGER.warning("PointNet CUDA unavailable; falling back to CPU: %s", error)

    def run_model(self, event_data, rng=None):
        self.last_stage_ms = {} if self._timing else None
        events = np.asarray(event_data, dtype=np.float32)
        if events.shape != EVENT_SHAPE or not np.isfinite(events).all():
            raise ValueError(f"PointNet requires finite events with shape {EVENT_SHAPE}")
        feeds = {"events": np.ascontiguousarray(events.T[None])}
        sampling_started = time.perf_counter() if self._timing else None
        if self.metadata["sampling"] == "pointnet-fps":
            indices = pointnet_fps_inputs(events, self.rng if rng is None else rng)
            feeds.update({f"fps{i}": value for i, value in enumerate(indices)})
        if self._timing:
            self.last_stage_ms["sampling"] = (
                (time.perf_counter() - sampling_started) * 1000.0
                if self.metadata["sampling"] == "pointnet-fps" else 0.0
            )
        model_started = time.perf_counter() if self._timing else None
        try:
            return self.session.run(None, feeds)[0]
        except Exception as exc:
            if "CUDAExecutionProvider" not in self.session.get_providers():
                raise
            import onnxruntime as ort

            if not _can_retry_on_cpu(exc, ort):
                raise
            self._report_cpu_fallback(exc)
            self.session = self._cpu_session(ort)
            if hasattr(self, "load_message"):
                self.load_message += f"\nCUDA failed; switched to CPU: {exc}"
            # Retry the same feeds, including FPS indices, exactly once.
            return self.session.run(None, feeds)[0]
        finally:
            # Include failed CUDA execution and CPU recovery in this stage.
            if self._timing:
                self.last_stage_ms["model"] = (time.perf_counter() - model_started) * 1000.0

    def predict(self, event_data):
        output = self.run_model(event_data)
        decode_started = time.perf_counter() if self._timing else None
        if self.decoder is not None:
            output = self.decoder.decode(output)
        values = np.asarray(output, dtype=np.float32).reshape(-1)
        if values.shape != (5,) or not np.isfinite(values).all():
            raise ValueError("PointNet returned invalid ellipse parameters")
        if self._timing:
            self.last_stage_ms["decode"] = (time.perf_counter() - decode_started) * 1000.0
        return values.tolist()
