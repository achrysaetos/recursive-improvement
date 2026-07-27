# Third-party notices

## mini-swe-agent

The editable organism in `src/rsi/organism/` is an original, typed adaptation
of ideas from mini-swe-agent v2:

- Upstream: https://github.com/SWE-agent/mini-swe-agent
- Source commit: `a83fcae82d2a08f0ee0c688f9d137b3566c097f8`
- License: MIT; see `LICENSES/mini-swe-agent-MIT.txt`
- Copyright: 2025 Kilian A. Lieret and Carlos E. Jimenez

Adapted concepts include its compact linear agent loop, one-command prompt
convention, bash tool-call validation, consecutive format-error recovery,
fresh-shell action semantics, explicit submission marker, and head/tail
observation truncation.

This project rewrites those concepts around provider-neutral typed ports and
keeps model access, execution, accounting, evaluator logic, and hard resource
limits outside the editable organism.
