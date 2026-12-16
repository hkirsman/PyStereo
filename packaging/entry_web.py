"""PyInstaller entrypoint: run the Flask web UI (``app.py``)."""

from __future__ import annotations

import multiprocessing


def main() -> None:
    import argparse

    from pystereo_core.logging_config import ensure_stdio

    # Before any import that may touch logging or torch progress bars.
    ensure_stdio()
    # No basicConfig here: it would claim the root logger, and app.py's
    # ensure_stderr_info_logging only attaches the file handler while the root
    # is still bare. Configuring it first cost the packaged build every
    # pystereo_core and werkzeug record - stderr is /dev/null in a windowed
    # app, so the log file held nothing but "pystereo-web" lines.
    from pystereo_core._version import __version__
    from app import (
        LOGGER,
        OUTPUTS_DIR,
        app,
        listen_host,
        log_network_url,
        set_listen_address,
    )

    parser = argparse.ArgumentParser(description="PyStereo web server")
    parser.add_argument(
        "--host",
        default=None,
        help="Bind address (default: 127.0.0.1, or 0.0.0.0 when other devices "
        "on the network are allowed to connect)",
    )
    parser.add_argument("--port", type=int, default=8766, help="Port (default: 8766)")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="No launch dialog or browser; log the URL and run the server only",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Show the launch dialog but do not open the browser automatically",
    )
    args = parser.parse_args()
    args.host = listen_host(args.host)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGGER.info("PyStereo web %s - http://%s:%d", __version__, args.host, args.port)
    log_network_url(args.host, args.port)
    from app import WEB_LOG_PATH

    if WEB_LOG_PATH is not None:
        LOGGER.info("Log file: %s", WEB_LOG_PATH)

    def _start_server() -> None:
        set_listen_address(args.host, args.port)
        app.run(host=args.host, port=args.port, debug=False, threaded=True)

    if args.headless:
        from pystereo_core.web_launch_dialog import ensure_port_available

        ensure_port_available(args.host, args.port, gui=False)
        _start_server()
        return

    from pystereo_core.web_launch_dialog import run_server_with_launch_dialog

    run_server_with_launch_dialog(
        host=args.host,
        port=args.port,
        version=__version__,
        start_server=_start_server,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
