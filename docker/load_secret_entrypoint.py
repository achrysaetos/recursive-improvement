#!/usr/local/bin/python3.12
"""One-shot credential-loader shim used only through docker exec stdin."""

from rsi.container_gateway import load_secret_main

raise SystemExit(load_secret_main())
