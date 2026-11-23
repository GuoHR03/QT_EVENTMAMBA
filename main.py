import sys
import traceback

from app.bootstrap import configure_runtime
from app.logging_config import configure_application_logging, write_crash_report
from app.runtime_smoke import runtime_smoke_exit_code


_exception_dispatcher = None


def create_exception_dispatcher(application):
    from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
    from PyQt6.QtWidgets import QMessageBox

    class ExceptionDispatcher(QObject):
        error = pyqtSignal(str)

        def __init__(self):
            super().__init__(application)
            self.error.connect(self.show_error)

        @pyqtSlot(str)
        def show_error(self, details):
            QMessageBox.critical(application.activeWindow(), "UI_Event 发生错误", "程序遇到未处理的错误，需要退出。" + details)
            application.exit(1)

    return ExceptionDispatcher()


def exception_hook(exctype, value, tb):
    crash_path = None
    try:
        crash_path = write_crash_report(exctype, value, tb)
    except Exception:
        traceback.print_exception(exctype, value, tb)

    try:
        from PyQt6.QtWidgets import QApplication, QMessageBox

        application = QApplication.instance()
        if application is None:
            traceback.print_exception(exctype, value, tb)
            return
        details = f"\n\n崩溃日志：{crash_path}" if crash_path else ""
        if _exception_dispatcher is not None:
            _exception_dispatcher.error.emit(details)
            return
        from PyQt6.QtCore import QThread
        if QThread.currentThread() != application.thread():
            traceback.print_exception(exctype, value, tb)
            return
        QMessageBox.critical(
            application.activeWindow(),
            "UI_Event 发生错误",
            "程序遇到未处理的错误，需要退出。" + details,
        )
        application.exit(1)
    except Exception:
        traceback.print_exception(exctype, value, tb)


def main():
    global _exception_dispatcher
    smoke_exit_code = runtime_smoke_exit_code()
    if smoke_exit_code is not None:
        raise SystemExit(smoke_exit_code)

    configure_runtime(__file__)
    if "--ui-smoke-test" in sys.argv:
        from tools.smoke_ui_window import run_smoke_test
        raise SystemExit(run_smoke_test())
    try:
        configure_application_logging()
    except Exception:
        # A read-only or invalid log directory must not prevent the UI from
        # starting. The exception hook retains a stderr fallback.
        traceback.print_exc()
    sys.excepthook = exception_hook

    from PyQt6.QtWidgets import QApplication

    from app.widget import MainWindow

    app = QApplication(sys.argv)
    _exception_dispatcher = create_exception_dispatcher(app)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()
