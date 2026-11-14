"""Print the first free local port from 8501 to 8520 (used by start.sh / start.bat)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agrismart.utils.ports import find_free_port  # noqa: E402

if __name__ == "__main__":
    port = find_free_port()
    if port is not None:
        print(port)
