#!/usr/local/bin/python3.12
"""Minimal executable shim for the selected trusted-gateway modules."""

from rsi.container_gateway import main

raise SystemExit(main())
