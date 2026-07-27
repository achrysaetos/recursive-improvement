"""Fixed gateway usage-export entrypoint copied into the trusted image."""

from rsi.container_gateway import export_usage_main

raise SystemExit(export_usage_main())
