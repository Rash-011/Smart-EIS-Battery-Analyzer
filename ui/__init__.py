"""PySide6 desktop UI of the EIS Analyzer (Step 5+).

Start it with:  python app.py
"""
import os

# pyqtgraph supports several Qt bindings; make sure it uses the same one as the app.
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")
