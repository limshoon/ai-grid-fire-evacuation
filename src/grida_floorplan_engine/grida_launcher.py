"""Windows desktop launcher for the offline GRIDA bundle."""

from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser

from runtime_paths import DATA_ROOT, ensure_runtime_directories


def find_available_port(start: int = 5001, attempts: int = 20) -> int:
    """Return the first available loopback port."""
    for port in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("GRIDA가 사용할 로컬 포트를 찾지 못했습니다.")


def open_when_ready(url: str) -> None:
    """Open the default browser after the local server responds."""
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"{url}healthz", timeout=0.4) as response:
                if response.status == 200:
                    if os.getenv("GRIDA_NO_BROWSER") != "1":
                        opened = webbrowser.open(url, new=1)
                        if not opened and hasattr(os, "startfile"):
                            os.startfile(url)  # type: ignore[attr-defined]
                    return
        except OSError:
            time.sleep(0.1)
    logging.error("Local server did not become ready: %s", url)


def configure_startup_logging() -> None:
    """Prepare writable logs before importing native extension modules."""
    ensure_runtime_directories()
    if sys.stdout is None:
        sys.stdout = (DATA_ROOT / "grida_stdout.log").open(
            "a", encoding="utf-8", buffering=1
        )
    if sys.stderr is None:
        sys.stderr = (DATA_ROOT / "grida_stderr.log").open(
            "a", encoding="utf-8", buffering=1
        )
    logging.basicConfig(
        filename=DATA_ROOT / "grida.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        encoding="utf-8",
    )


def report_startup_failure(error: BaseException) -> None:
    """Persist early import failures and show the exact diagnostic location."""
    details = "".join(
        traceback.format_exception(type(error), error, error.__traceback__)
    )
    report_path = DATA_ROOT / "startup_error.txt"
    try:
        report_path.write_text(details, encoding="utf-8")
    except OSError:
        report_path = DATA_ROOT / "grida_stderr.log"
        try:
            with report_path.open("a", encoding="utf-8") as stream:
                stream.write(details)
        except OSError:
            pass

    summary = f"{type(error).__name__}: {error}"
    message = (
        "GRIDA를 시작하지 못했습니다.\n\n"
        f"{summary[:700]}\n\n"
        "진단 파일:\n"
        f"{report_path}\n\n"
        "이 파일을 개발자에게 전달해 주세요."
    )
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(  # type: ignore[attr-defined]
            None,
            message,
            "GRIDA 시작 오류",
            0x10,
        )
    except Exception:
        if sys.stderr is not None:
            print(message, file=sys.stderr)


def main() -> None:
    configure_startup_logging()
    try:
        # Import after logging is ready so NumPy/OpenCV/scikit-image DLL
        # failures on another PC are captured in startup_error.txt.
        from web_app import app
    except BaseException as error:
        report_startup_failure(error)
        raise SystemExit(1) from error

    port = find_available_port(int(os.getenv("PORT", "5001")))
    url = f"http://127.0.0.1:{port}/"
    threading.Thread(
        target=open_when_ready,
        args=(url,),
        daemon=True,
        name="grida-browser-launcher",
    ).start()
    logging.info("Starting GRIDA offline bundle at %s", url)
    app.run(
        host="127.0.0.1",
        port=port,
        debug=False,
        use_reloader=False,
        threaded=True,
    )


if __name__ == "__main__":
    main()
