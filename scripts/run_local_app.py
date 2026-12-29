"""Start Streamlit using the project's installed packages and available Python."""
import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".venv/Lib/site-packages"))
sys.path.insert(0, str(ROOT))
from streamlit.web.cli import main  # noqa: E402

sys.argv = ["streamlit", "run", str(ROOT / "streamlit_app.py"),
            "--server.address=127.0.0.1", "--server.port=8501"]
main()
