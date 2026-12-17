from dataclasses import dataclass

import pytest

from app.model_selection_coordinator import ModelSelectionCoordinator, ModelSelectionPorts


class Signal:
    def __init__(self):
        self.callbacks = []

    def connect(self, callback):
        self.callbacks.append(callback)


class ModelCombo:
    """Selection port double; the real widget is covered by UI smoke tests."""

    def __init__(self):
        self.items = []
        self.index = 0
        self.blocked = False
        self.currentIndexChanged = Signal()

    def addItem(self, label, data):
        self.items.append(data)

    def count(self):
        return len(self.items)

    def itemData(self, index):
        return self.items[index]

    def currentData(self):
        return self.itemData(self.index)

    def currentIndex(self):
        return self.index

    def setCurrentIndex(self, index):
        changed = index != self.index
        self.index = index
        if changed and not self.blocked:
            for callback in self.currentIndexChanged.callbacks:
                callback(index)

    def removeItem(self, index):
        self.items.pop(index)
        if self.index >= len(self.items):
            self.index = len(self.items) - 1

    def blockSignals(self, blocked):
        previous, self.blocked = self.blocked, blocked
        return previous

    def signalsBlocked(self):
        return self.blocked

    def setToolTip(self, tooltip):
        self.tooltip = tooltip

    def setItemData(self, index, data, role):
        pass


@dataclass
class Controller:
    weights_path: object = None
    inference_runtime_kind: str = "windows"
    mode: str = "center"
    running: bool = False

    def is_inference_running(self):
        return self.running

    def set_weights_path(self, path):
        self.weights_path = path
        return path

    def apply_prediction_mode(self, mode):
        changed = self.mode != mode
        self.mode = mode
        return changed


@pytest.fixture
def selection():
    combo = ModelCombo()
    combo.addItem("选择模型", None)
    controller = Controller()
    displayed, problems = [], []
    state = {"busy": False, "models": [
        {"id": "center", "label": "center.onnx", "path": "center.onnx", "mode": "center"},
        {"id": "ellipse", "label": "ellipse.onnx", "path": "ellipse.onnx", "mode": "ellipse"},
        {"id": "pointnet2_fused_vsa", "label": "fused.onnx", "path": "fused.onnx", "mode": "ellipse"},
    ]}
    coordinator = ModelSelectionCoordinator(
        ModelSelectionPorts(
            controller=controller, combo=combo,
            set_weight_file=displayed.append,
            set_selected_mode=controller.apply_prediction_mode,
            current_mode=lambda: controller.mode,
            operation_busy=lambda: state["busy"],
            report_problem=problems.append,
        ),
        catalog_loader=lambda runtime, on_error: state["models"],
    )
    coordinator.populate()
    yield coordinator, controller, combo, state, displayed, problems


def test_mode_switch_restores_custom_model_without_recursive_combo_signals(selection, tmp_path):
    coordinator, controller, combo, state, displayed, _ = selection
    changes = []
    combo.currentIndexChanged.connect(changes.append)
    coordinator.align_to_mode("ellipse")
    assert controller.weights_path == "fused.onnx"
    assert changes == []

    custom_path = str(tmp_path / "custom.onnx")
    controller.weights_path = custom_path
    controller.mode = "ellipse"
    coordinator.sync_selected_model()
    assert combo.currentData()["custom"] is True
    coordinator.align_to_mode("center")
    coordinator.align_to_mode("ellipse")
    assert controller.weights_path == custom_path
    assert displayed[-1] == custom_path
    assert changes == []


@pytest.mark.parametrize("blocker", ["running", "busy"])
def test_selection_cannot_change_model_during_inference_or_worker_operation(selection, blocker):
    coordinator, controller, combo, state, displayed, _ = selection
    controller.weights_path = "center.onnx"
    if blocker == "running":
        controller.running = True
    else:
        state["busy"] = True
    coordinator.select(2)
    assert controller.weights_path == "center.onnx"
    assert controller.mode == "center"
    assert displayed == []
    # The dropdown must show the applied model, not the rejected one.
    assert combo.currentIndex() == 1


def test_missing_mode_clears_model_and_restores_prior_signal_blocking(selection):
    coordinator, controller, combo, state, displayed, _ = selection
    coordinator.align_to_mode("center")
    state["models"] = state["models"][:1]
    combo.blockSignals(True)
    coordinator.align_to_mode("ellipse")
    assert controller.weights_path is None
    assert combo.currentIndex() == 0
    assert combo.signalsBlocked()
    assert displayed[-1] == ""


def test_catalog_errors_are_reported_once_across_repeated_discovery(selection):
    coordinator, controller, combo, state, displayed, problems = selection

    def broken_catalog(runtime, on_error):
        on_error("目录不可读")
        return []

    coordinator.catalog_loader = broken_catalog
    coordinator.available_models()
    coordinator.available_models()
    assert problems == ["目录不可读"]


def test_repeated_manual_selection_replaces_custom_combo_entry(selection, tmp_path):
    coordinator, controller, combo, state, displayed, _ = selection
    for name in ("first.onnx", "second.onnx"):
        controller.weights_path = str(tmp_path / name)
        coordinator.sync_selected_model()
    custom = [combo.itemData(i) for i in range(1, combo.count())
              if combo.itemData(i).get("custom")]
    assert len(custom) == 1
    assert custom[0]["path"] == str(tmp_path / "second.onnx")
