"""EIS Battery Analyzer - desktop app.

    python app.py

(main.py is the command-line version of the same backend.)
"""
from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    app = QApplication(sys.argv)
    app.setApplicationName("EIS Analyzer")
    app.setOrganizationName("EISAnalyzer")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
