"""Own model discovery, selection, and per-mode selection history."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, TypedDict

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox

from .controller_ports import ModelSelectionController
from . import model_catalog
from .model_catalog import model_display_name


class DeployedModel(TypedDict, total=False):
    id: str
    label: str
    description: str
    mode: str
    path: str
    custom: bool


@dataclass(frozen=True)
class ModelSelectionPorts:
    controller: ModelSelectionController
    combo: QComboBox
    set_weight_file: Callable[[str], None]
    set_selected_mode: Callable[[str], None]
    current_mode: Callable[[], str]
    operation_busy: Callable[[], bool]
    report_problem: Callable[[str], None]


class ModelSelectionCoordinator:
    def __init__(self, ports: ModelSelectionPorts, catalog_loader=None):
        self.ports = ports
        self.catalog_loader = catalog_loader if catalog_loader is not None else model_catalog.deployed_models
        self._selected_by_mode: Dict[str, DeployedModel] = {}
        self._reported_problems: Set[str] = set()

    def available_models(self) -> List[DeployedModel]:
        return self.catalog_loader(
            self.ports.controller.inference_runtime_kind,
            on_error=self._report_problem,
        )

    def _report_problem(self, message: str) -> None:
        if message not in self._reported_problems:
            self._reported_problems.add(message)
            self.ports.report_problem(message)

    def populate(self) -> None:
        combo = self.ports.combo
        for model in self.available_models():
            combo.addItem(model["label"], model)
            combo.setItemData(
                combo.count() - 1, self._tooltip(model), Qt.ItemDataRole.ToolTipRole
            )

    def select(self, index: int) -> None:
        ports = self.ports
        if ports.controller.is_inference_running() or ports.operation_busy():
            self._restore_selection_silently()
            return
        model = ports.combo.itemData(index)
        if not model:
            self.sync_selected_model()
            return
        ports.controller.set_weights_path(model["path"])
        self._remember_and_display(model)
        ports.set_selected_mode(model["mode"])
        ports.controller.apply_prediction_mode(model["mode"])

    def _restore_selection_silently(self) -> None:
        """Show the applied model again after a rejected selection."""
        combo = self.ports.combo
        applied = self.ports.controller.weights_path
        target = 0
        if applied:
            for index in range(1, combo.count()):
                data = combo.itemData(index)
                if isinstance(data, dict) and data.get("path") == applied:
                    target = index
                    break
        with self._blocked_combo():
            combo.setCurrentIndex(target)

    def sync_selected_model(self) -> None:
        ports = self.ports
        selected = ports.controller.weights_path
        if not selected:
            return
        models = self.available_models()
        match = next(
            (model for model in models
             if Path(selected).resolve() == Path(model["path"]).resolve()), None
        )
        with self._blocked_combo() as combo:
            for index in range(combo.count() - 1, 0, -1):
                if combo.itemData(index).get("custom"):
                    combo.removeItem(index)
            if match is None:
                name = model_display_name(selected)
                same_name = next((m for m in models if m["label"] == name), None)
                match = {
                    "label": name, "path": selected, "custom": True,
                    "mode": same_name["mode"] if same_name else ports.current_mode(),
                }
            self._select_combo_model(match)
        ports.set_selected_mode(match["mode"])
        self._remember_and_display(match, selected)
        ports.controller.apply_prediction_mode(match["mode"])

    def align_to_mode(self, mode: str) -> None:
        ports = self.ports
        selected = ports.combo.currentData()
        if selected and selected["mode"] == mode:
            return
        model = self._selected_by_mode.get(mode)
        if model is None:
            candidates = [m for m in self.available_models() if m["mode"] == mode]
            model = next(
                (m for m in candidates if m["id"] == "pointnet2_fused_vsa"),
                candidates[0] if candidates else None,
            )
        if model is None:
            ports.controller.set_weights_path(None)
            with self._blocked_combo() as combo:
                combo.setCurrentIndex(0)
            ports.set_weight_file("")
            return
        ports.controller.set_weights_path(model["path"])
        with self._blocked_combo():
            self._select_combo_model(model)
        self._remember_and_display(model)

    def _select_combo_model(self, model: DeployedModel) -> None:
        combo = self.ports.combo
        for index in range(1, combo.count()):
            if combo.itemData(index)["path"] == model["path"]:
                combo.setCurrentIndex(index)
                return
        combo.addItem(model["label"], model)
        combo.setCurrentIndex(combo.count() - 1)
        combo.setItemData(combo.currentIndex(), self._tooltip(model),
                          Qt.ItemDataRole.ToolTipRole)

    def _remember_and_display(self, model: DeployedModel,
                              path: Optional[str] = None) -> None:
        self._selected_by_mode[model["mode"]] = model
        self.ports.set_weight_file(path or model["path"])
        self.ports.combo.setToolTip(self._tooltip(model, path))

    @staticmethod
    def _tooltip(model: DeployedModel, path: Optional[str] = None) -> str:
        return model.get("description", model["label"]) + "\n" + (path or model["path"])

    @contextmanager
    def _blocked_combo(self):
        combo = self.ports.combo
        previous = combo.blockSignals(True)
        try:
            yield combo
        finally:
            combo.blockSignals(previous)
