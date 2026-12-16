"""Root Streamlit entrypoint for Streamlit Community Cloud and local runs.

Delegates directly to dashboard/app.py so both `streamlit run streamlit_app.py`
and `streamlit run dashboard/app.py` behave identically.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "dashboard" / "app.py"), run_name="__main__")
