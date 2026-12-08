import socket
import subprocess
import sys
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PORT = 8501

server = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "dashboard" / "app.py"),
        "--server.port",
        str(PORT),
        "--server.headless",
        "true",
    ],
    cwd=ROOT,
)

for _ in range(100):
    with socket.socket() as sock:
        sock.settimeout(0.1)
        if sock.connect_ex(("127.0.0.1", PORT)) == 0:
            webbrowser.open_new_tab(f"http://localhost:{PORT}")
            break

try:
    return_code = server.wait()
except KeyboardInterrupt:
    server.terminate()
    server.wait()
else:
    sys.exit(return_code)
