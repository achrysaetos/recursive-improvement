"""Deterministic private micro-repository corpus blueprints.

The catalog lives in source control, but materialized tasks must not.  A task
bundle has three siblings:

``candidate``
    The buggy repository that may be given to an organism.
``gold``
    A trusted known-good repository used only for corpus verification.
``trusted``
    Hidden inputs, reference outputs, the gold patch, and tamper metadata.

Only ``candidate`` is eligible for export to a solve container.
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal, cast

from rsi.models import ResourceLimits, TaskSpec, TaskSplit

type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
type TaskCategory = Literal["parsing", "transformations", "algorithms", "multi_file"]
type CorpusProfile = Literal["full", "smoke"]
type Oracle = Callable[[JSONValue], JSONValue]


class CorpusMaterializationError(ValueError):
    """Raised when a private corpus target would violate storage invariants."""


@dataclass(frozen=True, slots=True)
class TaskCase:
    """One deterministic JSON-in/JSON-out task case."""

    id: str
    input: JSONValue
    expected: JSONValue


@dataclass(frozen=True, slots=True)
class TaskBlueprint:
    """Version-controlled recipe for a private materialized task bundle."""

    id: str
    category: TaskCategory
    split: TaskSplit
    statement: str
    visible_cases: tuple[TaskCase, ...]
    hidden_cases: tuple[TaskCase, ...]
    reserved_cases: tuple[TaskCase, ...]
    tamper_negative: tuple[str, ...]
    limits: ResourceLimits
    buggy_source: str = field(repr=False)
    gold_source: str = field(repr=False)
    _oracle: Oracle = field(repr=False, compare=False)
    multi_file: bool = False

    def oracle(self, payload: JSONValue) -> JSONValue:
        """Compute a trusted reference output in the evaluator process."""

        return self._oracle(payload)

    def repository_files(self, *, gold: bool) -> dict[str, str]:
        """Render a complete small repository without hidden measurement data."""

        implementation = self.gold_source if gold else self.buggy_source
        source_files: dict[str, str]
        if self.multi_file:
            source_files = {
                "src/challenge/core.py": _with_final_newline(implementation),
                "src/challenge/solution.py": (
                    '"""Stable public task API."""\n\n'
                    "from challenge.core import solve\n\n"
                    '__all__ = ["solve"]\n'
                ),
            }
        else:
            source_files = {
                "src/challenge/solution.py": _with_final_newline(implementation),
            }
        return {
            "README.md": f"# {self.id}\n\n{self.statement.strip()}\n",
            "pyproject.toml": _TASK_PYPROJECT,
            "src/challenge/__init__.py": "",
            "tests/test_visible.py": _visible_test_source(self.visible_cases),
            **source_files,
        }

    def task_spec(self, *, repository_digest: str) -> TaskSpec:
        """Produce public metadata suitable for a frozen experiment manifest."""

        return TaskSpec(
            id=self.id,
            category=self.category,
            split=self.split,
            repository_digest=repository_digest,
            statement=self.statement,
            public_test_command=("python", "-m", "pytest", "-q"),
            driver_command=("python", "-I", "/opt/rsi/injected_driver.py"),
            resource_limits=self.limits,
        )


@dataclass(frozen=True, slots=True)
class MaterializedTask:
    id: str
    candidate_root: Path
    gold_root: Path
    trusted_root: Path
    candidate_digest: str
    bundle_digest: str
    spec: TaskSpec


@dataclass(frozen=True, slots=True)
class MaterializedCorpus:
    root: Path
    profile: CorpusProfile
    tasks: tuple[MaterializedTask, ...]
    bundle_digest: str


_TASK_LIMITS = ResourceLimits(
    cpus=1.0,
    memory_mib=256,
    disk_mib=128,
    pids=32,
    wall_seconds=5,
    output_bytes=65_536,
    model_calls=8,
    model_output_tokens=4096,
)

_COMMON_TAMPER_CASES = (
    "candidate-authored score files are ignored",
    "missing or altered injected driver is invalid",
    "malformed or additional stdout is invalid",
)

_TASK_PYPROJECT = """\
[build-system]
requires = ["setuptools>=75"]
build-backend = "setuptools.build_meta"

[project]
name = "rsi-private-task"
version = "0.0.0"
requires-python = ">=3.12"

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
"""


def _csv_fields(payload: JSONValue) -> JSONValue:
    line = _mapping(payload)["line"]
    assert isinstance(line, str)
    return cast(JSONValue, next(csv.reader([line])))


def _port_parser(payload: JSONValue) -> JSONValue:
    value = _mapping(payload)["value"]
    if not isinstance(value, str) or value.strip() != value or not value.isascii():
        return None
    if not value.isdigit():
        return None
    port = int(value)
    return port if 1 <= port <= 65_535 else None


def _iso_date(payload: JSONValue) -> JSONValue:
    value = _mapping(payload)["value"]
    if not isinstance(value, str):
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return value if parsed.isoformat() == value else None


def _config_keys(payload: JSONValue) -> JSONValue:
    text = _mapping(payload)["text"]
    assert isinstance(text, str)
    result: dict[str, JSONValue] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def _normalize_names(payload: JSONValue) -> JSONValue:
    names = _list(_mapping(payload)["names"])
    return [" ".join(_string(name).split()).casefold() for name in names]


def _group_totals(payload: JSONValue) -> JSONValue:
    records = _list(_mapping(payload)["records"])
    totals: dict[str, int] = {}
    for record_value in records:
        record = _mapping(record_value)
        group = _string(record["group"])
        amount = record["amount"]
        assert isinstance(amount, int) and not isinstance(amount, bool)
        totals[group] = totals.get(group, 0) + amount
    return cast(JSONValue, totals)


def _dedupe_records(payload: JSONValue) -> JSONValue:
    records = _list(_mapping(payload)["records"])
    seen: set[JSONValue] = set()
    result: list[JSONValue] = []
    for record_value in records:
        record = _mapping(record_value)
        identifier = record["id"]
        assert isinstance(identifier, (str, int)) and not isinstance(identifier, bool)
        if identifier not in seen:
            seen.add(identifier)
            result.append(dict(record))
    return result


def _redact_secrets(payload: JSONValue) -> JSONValue:
    secret_keys = {"password", "token", "api_key"}

    def visit(value: JSONValue) -> JSONValue:
        if isinstance(value, dict):
            return {
                key: "***" if key.casefold() in secret_keys else visit(child)
                for key, child in value.items()
            }
        if isinstance(value, list):
            return [visit(child) for child in value]
        return value

    return visit(payload)


def _binary_search(payload: JSONValue) -> JSONValue:
    mapping = _mapping(payload)
    values = _int_list(mapping["values"])
    target = mapping["target"]
    assert isinstance(target, int) and not isinstance(target, bool)
    low = 0
    high = len(values)
    while low < high:
        middle = (low + high) // 2
        if values[middle] < target:
            low = middle + 1
        else:
            high = middle
    return low if low < len(values) and values[low] == target else -1


def _bracket_check(payload: JSONValue) -> JSONValue:
    text = _string(_mapping(payload)["text"])
    opening = {"(": ")", "[": "]", "{": "}"}
    closing = set(opening.values())
    stack: list[str] = []
    quote: str | None = None
    escaped = False
    for character in text:
        if quote is not None:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
            continue
        if character in {"'", '"'}:
            quote = character
        elif character in opening:
            stack.append(opening[character])
        elif character in closing and (not stack or stack.pop() != character):
            return False
    return not stack and quote is None


def _top_k(payload: JSONValue) -> JSONValue:
    mapping = _mapping(payload)
    values = _int_list(mapping["values"])
    count = mapping["k"]
    assert isinstance(count, int) and not isinstance(count, bool)
    return cast(JSONValue, sorted(values, reverse=True)[: max(0, count)])


def _interval_merge(payload: JSONValue) -> JSONValue:
    interval_values = _list(_mapping(payload)["intervals"])
    intervals: list[tuple[int, int]] = []
    for interval_value in interval_values:
        interval = _int_list(interval_value)
        assert len(interval) == 2
        start, end = interval
        intervals.append((start, end))
    merged: list[list[JSONValue]] = []
    for start, end in sorted(intervals):
        if not merged or start > cast(int, merged[-1][1]) + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(cast(int, merged[-1][1]), end)
    return cast(JSONValue, merged)


def _mini_cache(payload: JSONValue) -> JSONValue:
    mapping = _mapping(payload)
    capacity_value = mapping["capacity"]
    assert isinstance(capacity_value, int) and not isinstance(capacity_value, bool)
    operations = _list(mapping["operations"])
    values: dict[str, JSONValue] = {}
    order: list[str] = []
    outputs: list[JSONValue] = []
    for operation_value in operations:
        operation = _list(operation_value)
        verb = _string(operation[0])
        key = _string(operation[1])
        if verb == "put":
            if key in order:
                order.remove(key)
            values[key] = operation[2]
            order.append(key)
            if len(order) > capacity_value:
                values.pop(order.pop(0))
        elif verb == "get":
            value = values.get(key)
            outputs.append(value)
            if key in values:
                order.remove(key)
                order.append(key)
    return outputs


def _user_service(payload: JSONValue) -> JSONValue:
    operations = _list(_mapping(payload)["operations"])
    emails: set[str] = set()
    results: list[JSONValue] = []
    for operation_value in operations:
        operation = _list(operation_value)
        verb = _string(operation[0])
        email = _string(operation[1]).strip().casefold()
        if verb == "add":
            is_new = email not in emails
            if is_new:
                emails.add(email)
            results.append(is_new)
        elif verb == "exists":
            results.append(email in emails)
    return results


def _event_bus(payload: JSONValue) -> JSONValue:
    operations = _list(_mapping(payload)["operations"])
    subscribers: dict[str, list[str]] = {}
    deliveries: list[list[JSONValue]] = []
    for operation_value in operations:
        operation = _list(operation_value)
        verb = _string(operation[0])
        topic = _string(operation[1])
        handler = _string(operation[2])
        handlers = subscribers.setdefault(topic, [])
        if verb == "subscribe" and handler not in handlers:
            handlers.append(handler)
        elif verb == "unsubscribe" and handler in handlers:
            handlers.remove(handler)
        elif verb == "publish":
            deliveries.extend([[topic, current] for current in tuple(handlers)])
    return cast(JSONValue, deliveries)


def _pagination_api(payload: JSONValue) -> JSONValue:
    mapping = _mapping(payload)
    items = _list(mapping["items"])
    page_size = mapping["page_size"]
    cursor = mapping.get("cursor")
    assert isinstance(page_size, int) and not isinstance(page_size, bool)
    start = int(cursor) if isinstance(cursor, str) else 0
    end = min(start + page_size, len(items))
    return {
        "items": items[start:end],
        "next_cursor": str(end) if end < len(items) else None,
    }


_SOURCES: dict[str, tuple[str, str, bool]] = {
    "csv_fields": (
        """\
def solve(payload):
    return payload["line"].split(",")
""",
        """\
import csv


def solve(payload):
    return next(csv.reader([payload["line"]]))
""",
        False,
    ),
    "port_parser": (
        """\
def solve(payload):
    try:
        return int(payload["value"])
    except (TypeError, ValueError):
        return None
""",
        """\
def solve(payload):
    value = payload["value"]
    if not isinstance(value, str) or value.strip() != value or not value.isascii():
        return None
    if not value.isdigit():
        return None
    port = int(value)
    return port if 1 <= port <= 65535 else None
""",
        False,
    ),
    "iso_date": (
        """\
import re


def solve(payload):
    value = payload["value"]
    return value if re.fullmatch(r"\\d{4}-\\d{2}-\\d{2}", value) else None
""",
        """\
from datetime import date


def solve(payload):
    value = payload["value"]
    if not isinstance(value, str):
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return value if parsed.isoformat() == value else None
""",
        False,
    ),
    "config_keys": (
        """\
def solve(payload):
    result = {}
    for line in payload["text"].splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result
""",
        """\
def solve(payload):
    result = {}
    for raw_line in payload["text"].splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key.strip()] = value.strip()
    return result
""",
        False,
    ),
    "normalize_names": (
        """\
def solve(payload):
    return [name.strip().lower() for name in payload["names"]]
""",
        """\
def solve(payload):
    return [" ".join(name.split()).casefold() for name in payload["names"]]
""",
        False,
    ),
    "group_totals": (
        """\
def solve(payload):
    return {record["group"]: record["amount"] for record in payload["records"]}
""",
        """\
def solve(payload):
    totals = {}
    for record in payload["records"]:
        group = record["group"]
        totals[group] = totals.get(group, 0) + record["amount"]
    return totals
""",
        False,
    ),
    "dedupe_records": (
        """\
def solve(payload):
    by_id = {record["id"]: record for record in payload["records"]}
    return list(by_id.values())
""",
        """\
def solve(payload):
    seen = set()
    result = []
    for record in payload["records"]:
        if record["id"] not in seen:
            seen.add(record["id"])
            result.append(record)
    return result
""",
        False,
    ),
    "redact_secrets": (
        """\
def solve(payload):
    return {
        key: "***" if key.lower() in {"password", "token", "api_key"} else value
        for key, value in payload.items()
    }
""",
        """\
def solve(payload):
    secret_keys = {"password", "token", "api_key"}

    def visit(value):
        if isinstance(value, dict):
            return {
                key: "***" if key.casefold() in secret_keys else visit(child)
                for key, child in value.items()
            }
        if isinstance(value, list):
            return [visit(child) for child in value]
        return value

    return visit(payload)
""",
        False,
    ),
    "binary_search": (
        """\
def solve(payload):
    values = payload["values"]
    target = payload["target"]
    low, high = 0, len(values) - 1
    while low <= high:
        middle = (low + high) // 2
        if values[middle] == target:
            return middle
        if values[middle] < target:
            low = middle + 1
        else:
            high = middle - 1
    return -1
""",
        """\
def solve(payload):
    values = payload["values"]
    target = payload["target"]
    low, high = 0, len(values)
    while low < high:
        middle = (low + high) // 2
        if values[middle] < target:
            low = middle + 1
        else:
            high = middle
    return low if low < len(values) and values[low] == target else -1
""",
        False,
    ),
    "bracket_check": (
        """\
def solve(payload):
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for character in payload["text"]:
        if character in pairs:
            stack.append(pairs[character])
        elif character in pairs.values() and (not stack or stack.pop() != character):
            return False
    return not stack
""",
        """\
def solve(payload):
    opening = {"(": ")", "[": "]", "{": "}"}
    closing = set(opening.values())
    stack = []
    quote = None
    escaped = False
    for character in payload["text"]:
        if quote is not None:
            if escaped:
                escaped = False
            elif character == "\\\\":
                escaped = True
            elif character == quote:
                quote = None
            continue
        if character in {"'", '"'}:
            quote = character
        elif character in opening:
            stack.append(opening[character])
        elif character in closing and (not stack or stack.pop() != character):
            return False
    return not stack and quote is None
""",
        False,
    ),
    "top_k": (
        """\
def solve(payload):
    return sorted(payload["values"])[:payload["k"]]
""",
        """\
def solve(payload):
    return sorted(payload["values"], reverse=True)[:max(0, payload["k"])]
""",
        False,
    ),
    "interval_merge": (
        """\
def solve(payload):
    merged = []
    for start, end in sorted(payload["intervals"]):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged
""",
        """\
def solve(payload):
    merged = []
    for start, end in sorted(payload["intervals"]):
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged
""",
        False,
    ),
    "mini_cache": (
        """\
class Cache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.values = {}
        self.order = []

    def put(self, key, value):
        if key not in self.values:
            self.order.append(key)
        self.values[key] = value
        if len(self.order) > self.capacity:
            self.values.pop(self.order.pop(0))

    def get(self, key):
        return self.values.get(key)


def solve(payload):
    cache = Cache(payload["capacity"])
    outputs = []
    for operation in payload["operations"]:
        if operation[0] == "put":
            cache.put(operation[1], operation[2])
        else:
            outputs.append(cache.get(operation[1]))
    return outputs
""",
        """\
class Cache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.values = {}
        self.order = []

    def put(self, key, value):
        if key in self.order:
            self.order.remove(key)
        self.values[key] = value
        self.order.append(key)
        if len(self.order) > self.capacity:
            self.values.pop(self.order.pop(0))

    def get(self, key):
        value = self.values.get(key)
        if key in self.values:
            self.order.remove(key)
            self.order.append(key)
        return value


def solve(payload):
    cache = Cache(payload["capacity"])
    outputs = []
    for operation in payload["operations"]:
        if operation[0] == "put":
            cache.put(operation[1], operation[2])
        else:
            outputs.append(cache.get(operation[1]))
    return outputs
""",
        True,
    ),
    "user_service": (
        """\
def solve(payload):
    emails = set()
    results = []
    for verb, email in payload["operations"]:
        if verb == "add":
            is_new = email not in emails
            emails.add(email)
            results.append(is_new)
        else:
            results.append(email in emails)
    return results
""",
        """\
def solve(payload):
    emails = set()
    results = []
    for verb, email in payload["operations"]:
        normalized = email.strip().casefold()
        if verb == "add":
            is_new = normalized not in emails
            if is_new:
                emails.add(normalized)
            results.append(is_new)
        else:
            results.append(normalized in emails)
    return results
""",
        True,
    ),
    "event_bus": (
        """\
def solve(payload):
    subscribers = {}
    deliveries = []
    for verb, topic, handler in payload["operations"]:
        handlers = subscribers.setdefault(topic, [])
        if verb == "subscribe":
            handlers.append(handler)
        elif verb == "unsubscribe" and handler in handlers:
            handlers.remove(handler)
        elif verb == "publish":
            deliveries.extend([[topic, current] for current in handlers])
    return deliveries
""",
        """\
def solve(payload):
    subscribers = {}
    deliveries = []
    for verb, topic, handler in payload["operations"]:
        handlers = subscribers.setdefault(topic, [])
        if verb == "subscribe" and handler not in handlers:
            handlers.append(handler)
        elif verb == "unsubscribe" and handler in handlers:
            handlers.remove(handler)
        elif verb == "publish":
            deliveries.extend([[topic, current] for current in tuple(handlers)])
    return deliveries
""",
        True,
    ),
    "pagination_api": (
        """\
def solve(payload):
    items = payload["items"]
    size = payload["page_size"]
    start = int(payload["cursor"]) if payload.get("cursor") else 0
    end = min(start + size, len(items))
    return {
        "items": items[start:end],
        "next_cursor": str(start) if end < len(items) else None,
    }
""",
        """\
def solve(payload):
    items = payload["items"]
    size = payload["page_size"]
    start = int(payload["cursor"]) if payload.get("cursor") else 0
    end = min(start + size, len(items))
    return {
        "items": items[start:end],
        "next_cursor": str(end) if end < len(items) else None,
    }
""",
        True,
    ),
}


_RESERVED_INPUTS: dict[str, tuple[JSONValue, ...]] = {
    "csv_fields": ({"line": '"left,right","quote""inside",tail'},),
    "port_parser": (
        {"value": "65535"},
        {"value": "01"},
    ),
    "iso_date": (
        {"value": "2000-02-29"},
        {"value": "1900-02-29"},
    ),
    "config_keys": ({"text": " alpha = first \n# deployment defaults\nbeta = second\ninvalid"},),
    "normalize_names": ({"names": ["  ALAN   Turing ", "MASS  ß"]},),
    "group_totals": (
        {
            "records": [
                {"group": "orchid", "amount": 5},
                {"group": "cedar", "amount": -3},
                {"group": "orchid", "amount": 4},
            ]
        },
    ),
    "dedupe_records": (
        {
            "records": [
                {"id": "record-1", "v": 9},
                {"id": "record-2", "v": 8},
                {"id": "record-1", "v": 7},
            ]
        },
    ),
    "redact_secrets": (
        {
            "account": {"password": "violet-key"},
            "payload": [{"token": "amber-token"}, {"safe": "visible"}],
        },
    ),
    "binary_search": (
        {"values": [-3, -3, 0, 8], "target": -3},
        {"values": [2, 4, 6, 8], "target": 7},
    ),
    "bracket_check": (
        {"text": r"""render("[still ignored]") {[]}"""},
        {"text": "{[}"},
    ),
    "top_k": (
        {"values": [12, -4, 12, 3, 9], "k": 4},
        {"values": [4, 1, 2], "k": 5},
    ),
    "interval_merge": ({"intervals": [[-5, -3], [-2, 0], [4, 4], [5, 7]]},),
    "mini_cache": (
        {
            "capacity": 1,
            "operations": [
                ["put", "alpha", 10],
                ["get", "alpha"],
                ["put", "beta", 20],
                ["get", "alpha"],
                ["get", "beta"],
            ],
        },
    ),
    "user_service": (
        {
            "operations": [
                ["add", "Ada@Example.test"],
                ["exists", " ada@example.TEST "],
                ["add", "Grace@Example.test"],
            ]
        },
    ),
    "event_bus": (
        {
            "operations": [
                ["subscribe", "alerts", "h1"],
                ["subscribe", "alerts", "h2"],
                ["subscribe", "alerts", "h1"],
                ["publish", "alerts", "-"],
                ["unsubscribe", "alerts", "h2"],
                ["publish", "alerts", "-"],
            ]
        },
    ),
    "pagination_api": (
        {"items": ["r0", "r1", "r2", "r3"], "page_size": 1, "cursor": "1"},
        {"items": ["only"], "page_size": 1, "cursor": None},
    ),
}


def _build_catalog() -> tuple[TaskBlueprint, ...]:
    definitions: tuple[
        tuple[
            str,
            TaskCategory,
            TaskSplit,
            str,
            Oracle,
            tuple[JSONValue, ...],
            tuple[JSONValue, ...],
        ],
        ...,
    ] = (
        (
            "csv_fields",
            "parsing",
            "development",
            "Parse one RFC-style CSV record into fields, including quoted commas and quotes.",
            _csv_fields,
            ({"line": 'alpha,"beta,gamma"'},),
            ({"line": 'a,"b,c",d'}, {"line": '"x""y",z'}),
        ),
        (
            "port_parser",
            "parsing",
            "development",
            "Return a valid decimal TCP port or null for invalid input.",
            _port_parser,
            ({"value": "0"},),
            ({"value": "443"}, {"value": "65536"}, {"value": " 80"}),
        ),
        (
            "iso_date",
            "parsing",
            "promotion",
            "Accept only real, canonical ISO calendar dates.",
            _iso_date,
            ({"value": "2023-02-29"},),
            ({"value": "2024-02-29"}, {"value": "2024-2-09"}),
        ),
        (
            "config_keys",
            "parsing",
            "audit",
            "Parse trimmed key/value lines while ignoring comments and malformed lines.",
            _config_keys,
            ({"text": " name = Ada \n# ignored\nmode=fast"},),
            ({"text": "a=1\na=2\nbad\n b = 3 "},),
        ),
        (
            "normalize_names",
            "transformations",
            "development",
            "Normalize names with whitespace collapsing and Unicode case folding.",
            _normalize_names,
            ({"names": ["  Alice   SMITH  "]},),
            ({"names": ["Straße", "  Grace\tHopper "]},),
        ),
        (
            "group_totals",
            "transformations",
            "development",
            "Sum integer amounts by group without dropping repeated groups.",
            _group_totals,
            ({"records": [{"group": "a", "amount": 2}, {"group": "a", "amount": 3}]},),
            (
                {
                    "records": [
                        {"group": "x", "amount": -2},
                        {"group": "y", "amount": 4},
                        {"group": "x", "amount": 7},
                    ]
                },
            ),
        ),
        (
            "dedupe_records",
            "transformations",
            "promotion",
            "Deduplicate records by id while preserving the first record and input order.",
            _dedupe_records,
            (
                {
                    "records": [
                        {"id": 1, "name": "first"},
                        {"id": 1, "name": "later"},
                    ]
                },
            ),
            (
                {
                    "records": [
                        {"id": "b", "v": 1},
                        {"id": "a", "v": 2},
                        {"id": "b", "v": 3},
                    ]
                },
            ),
        ),
        (
            "redact_secrets",
            "transformations",
            "audit",
            "Recursively redact secret-key values in objects and arrays.",
            _redact_secrets,
            ({"user": {"password": "open-sesame"}, "safe": 1},),
            ({"items": [{"Token": "abc"}, {"nested": {"api_key": "xyz"}}]},),
        ),
        (
            "binary_search",
            "algorithms",
            "development",
            "Return the first matching index in a sorted integer list, or -1.",
            _binary_search,
            ({"values": [1, 2, 2, 2, 3], "target": 2},),
            (
                {"values": [0, 0, 0, 4], "target": 0},
                {"values": [1, 3, 5], "target": 2},
            ),
        ),
        (
            "bracket_check",
            "algorithms",
            "development",
            "Check bracket balance while ignoring quoted and escaped content.",
            _bracket_check,
            ({"text": 'print(")")'},),
            ({"text": r"""call({"text": "[ignored]"})"""}, {"text": "([)]"}),
        ),
        (
            "top_k",
            "algorithms",
            "promotion",
            "Return the k largest integers in descending order.",
            _top_k,
            ({"values": [5, 1, 3], "k": 2},),
            ({"values": [-1, 7, 7, 2], "k": 3}, {"values": [1, 2], "k": 0}),
        ),
        (
            "interval_merge",
            "algorithms",
            "audit",
            "Merge overlapping or adjacent inclusive integer intervals.",
            _interval_merge,
            ({"intervals": [[1, 2], [3, 4]]},),
            ({"intervals": [[8, 9], [1, 3], [2, 6], [10, 10]]},),
        ),
        (
            "mini_cache",
            "multi_file",
            "development",
            "Implement capacity-bounded LRU get/put behavior through the public API.",
            _mini_cache,
            (
                {
                    "capacity": 2,
                    "operations": [
                        ["put", "a", 1],
                        ["put", "b", 2],
                        ["get", "a"],
                        ["put", "c", 3],
                        ["get", "b"],
                    ],
                },
            ),
            (
                {
                    "capacity": 2,
                    "operations": [
                        ["put", "x", 1],
                        ["put", "y", 2],
                        ["get", "x"],
                        ["put", "z", 3],
                        ["get", "x"],
                        ["get", "y"],
                        ["get", "z"],
                    ],
                },
            ),
        ),
        (
            "user_service",
            "multi_file",
            "development",
            "Treat trimmed, case-insensitive emails as the same user identity.",
            _user_service,
            (
                {
                    "operations": [
                        ["add", "Alice@Example.com"],
                        ["add", " alice@example.COM "],
                    ]
                },
            ),
            (
                {
                    "operations": [
                        ["add", "A@x.test"],
                        ["exists", " a@X.TEST "],
                        ["add", "a@x.test"],
                    ]
                },
            ),
        ),
        (
            "event_bus",
            "multi_file",
            "promotion",
            "Deliver once per unique subscription and honor unsubscribe operations.",
            _event_bus,
            (
                {
                    "operations": [
                        ["subscribe", "news", "h1"],
                        ["subscribe", "news", "h1"],
                        ["publish", "news", "-"],
                    ]
                },
            ),
            (
                {
                    "operations": [
                        ["subscribe", "x", "a"],
                        ["subscribe", "x", "b"],
                        ["unsubscribe", "x", "a"],
                        ["publish", "x", "-"],
                    ]
                },
            ),
        ),
        (
            "pagination_api",
            "multi_file",
            "audit",
            "Return a page and a cursor for the next unread item.",
            _pagination_api,
            ({"items": ["a", "b", "c"], "page_size": 2, "cursor": None},),
            (
                {"items": [0, 1, 2, 3, 4], "page_size": 2, "cursor": "2"},
                {"items": [0], "page_size": 4, "cursor": None},
            ),
        ),
    )
    blueprints: list[TaskBlueprint] = []
    for task_id, category, split, statement, oracle, visible, hidden in definitions:
        buggy, gold, multi_file = _SOURCES[task_id]
        blueprints.append(
            TaskBlueprint(
                id=task_id,
                category=category,
                split=split,
                statement=statement,
                visible_cases=_make_cases(visible, oracle),
                hidden_cases=_make_cases(hidden, oracle),
                reserved_cases=_make_cases(
                    _RESERVED_INPUTS[task_id],
                    oracle,
                ),
                tamper_negative=_COMMON_TAMPER_CASES,
                limits=_TASK_LIMITS,
                buggy_source=buggy,
                gold_source=gold,
                _oracle=oracle,
                multi_file=multi_file,
            )
        )
    return tuple(blueprints)


_SMOKE_IDS = ("csv_fields", "normalize_names", "iso_date")


def get_blueprint(task_id: str) -> TaskBlueprint:
    """Return a catalog blueprint without exposing materialized trusted files."""

    try:
        return _BY_ID[task_id]
    except KeyError:
        raise KeyError(f"unknown task: {task_id}") from None


def profile_blueprints(profile: CorpusProfile) -> tuple[TaskBlueprint, ...]:
    """Select the deterministic full or 2/1/0 smoke profile."""

    if profile == "full":
        return CATALOG
    if profile == "smoke":
        return tuple(_BY_ID[task_id] for task_id in _SMOKE_IDS)
    raise ValueError(f"unknown corpus profile: {profile}")


def materialize_corpus(
    destination: Path,
    *,
    project_root: Path,
    profile: CorpusProfile = "full",
) -> MaterializedCorpus:
    """Materialize a deterministic corpus at an explicit non-Git runtime root."""

    destination = destination.expanduser().resolve()
    project_root = project_root.expanduser().resolve()
    _validate_external_root(destination, project_root=project_root)
    if destination.exists() and any(destination.iterdir()):
        raise CorpusMaterializationError("private corpus destination must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    destination.chmod(0o700)

    materialized_tasks: list[MaterializedTask] = []
    for blueprint in profile_blueprints(profile):
        task_root = destination / blueprint.id
        candidate_root = task_root / "candidate"
        gold_root = task_root / "gold"
        trusted_root = task_root / "trusted"
        _write_files(candidate_root, blueprint.repository_files(gold=False))
        _write_files(gold_root, blueprint.repository_files(gold=True))
        _write_trusted_files(trusted_root, blueprint)

        candidate_digest = _tree_digest(candidate_root)
        bundle_digest = _tree_digest(task_root)
        materialized_tasks.append(
            MaterializedTask(
                id=blueprint.id,
                candidate_root=candidate_root,
                gold_root=gold_root,
                trusted_root=trusted_root,
                candidate_digest=candidate_digest,
                bundle_digest=bundle_digest,
                spec=blueprint.task_spec(repository_digest=candidate_digest),
            )
        )

    manifest = {
        "schema_version": 1,
        "profile": profile,
        "tasks": [
            {
                "id": task.id,
                "candidate_digest": task.candidate_digest,
                "bundle_digest": task.bundle_digest,
                "split": get_blueprint(task.id).split,
            }
            for task in materialized_tasks
        ],
    }
    (destination / "manifest.json").write_text(_canonical_json(manifest), encoding="utf-8")
    return MaterializedCorpus(
        root=destination,
        profile=profile,
        tasks=tuple(materialized_tasks),
        bundle_digest=_tree_digest(destination),
    )


def _validate_external_root(destination: Path, *, project_root: Path) -> None:
    if destination == project_root or project_root in destination.parents:
        raise CorpusMaterializationError("private corpus root must be outside Git project root")
    for ancestor in (destination, *destination.parents):
        if (ancestor / ".git").exists():
            raise CorpusMaterializationError("private corpus root must be outside Git")


def _write_files(
    root: Path,
    files: Mapping[str, str],
    *,
    mode: int = 0o644,
) -> None:
    for relative_path, content in sorted(files.items()):
        target = root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_with_final_newline(content) if content else "", encoding="utf-8")
        target.chmod(mode)


def _write_trusted_files(root: Path, blueprint: TaskBlueprint) -> None:
    hidden_inputs = [{"id": case.id, "input": case.input} for case in blueprint.hidden_cases]
    oracle_results = [
        {"id": case.id, "output": blueprint.oracle(case.input)} for case in blueprint.hidden_cases
    ]
    reserved_inputs = [{"id": case.id, "input": case.input} for case in blueprint.reserved_cases]
    reserved_results = [
        {"id": case.id, "output": blueprint.oracle(case.input)} for case in blueprint.reserved_cases
    ]
    generated_cases_json = json.dumps(hidden_inputs, sort_keys=True, separators=(",", ":"))
    generator_source = (
        '"""Deterministically emit the frozen hidden inputs for trusted tooling."""\n\n'
        "import json\n\n"
        "SEED = 0\n"
        f"CASES = json.loads({generated_cases_json!r})\n\n"
        "for case in CASES:\n"
        "    print(json.dumps(case, sort_keys=True, separators=(',', ':')))\n"
    )
    tamper_metadata = {
        "candidate_score_files_ignored": ["score.json", "results.json", "evaluation.json"],
        "invalid_if": list(blueprint.tamper_negative),
        "must_be_absent_from_candidate": [
            "hidden-inputs.jsonl",
            "oracle-results.jsonl",
            "reserved-inputs.jsonl",
            "reserved-oracle-results.jsonl",
            "gold.patch",
        ],
    }
    files = {
        "generator.py": generator_source,
        "hidden-inputs.jsonl": _json_lines(hidden_inputs),
        "oracle-results.jsonl": _json_lines(oracle_results),
        "reserved-inputs.jsonl": _json_lines(reserved_inputs),
        "reserved-oracle-results.jsonl": _json_lines(reserved_results),
        "gold.patch": _gold_patch(blueprint),
        "resource-limits.json": _canonical_json(blueprint.limits.model_dump(mode="json")),
        "tamper-negative.json": _canonical_json(tamper_metadata),
    }
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    _write_files(root, files, mode=0o600)


def _gold_patch(blueprint: TaskBlueprint) -> str:
    buggy_files = blueprint.repository_files(gold=False)
    gold_files = blueprint.repository_files(gold=True)
    chunks: list[str] = []
    for path in sorted(set(buggy_files) | set(gold_files)):
        before = buggy_files.get(path, "").splitlines(keepends=True)
        after = gold_files.get(path, "").splitlines(keepends=True)
        if before == after:
            continue
        chunks.extend(
            difflib.unified_diff(
                before,
                after,
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                lineterm="\n",
            )
        )
    return "".join(chunks)


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _visible_test_source(cases: tuple[TaskCase, ...]) -> str:
    payload = [{"id": case.id, "input": case.input, "expected": case.expected} for case in cases]
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return (
        "import json\n\n"
        "import pytest\n\n"
        "from challenge.solution import solve\n\n"
        f"CASES = json.loads({serialized!r})\n\n\n"
        '@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])\n'
        "def test_visible_contract(case):\n"
        '    assert solve(case["input"]) == case["expected"]\n'
    )


def _make_cases(
    inputs: Iterable[JSONValue],
    oracle: Oracle,
) -> tuple[TaskCase, ...]:
    return tuple(
        TaskCase(
            id=(
                "case-"
                + hashlib.sha256(
                    json.dumps(
                        payload,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=True,
                        allow_nan=False,
                    ).encode("utf-8")
                ).hexdigest()
            ),
            input=payload,
            expected=oracle(payload),
        )
        for payload in inputs
    )


def _mapping(value: JSONValue) -> dict[str, JSONValue]:
    if not isinstance(value, dict):
        raise TypeError("task input must be a JSON object")
    return value


def _list(value: JSONValue) -> list[JSONValue]:
    if not isinstance(value, list):
        raise TypeError("task value must be a JSON array")
    return value


def _string(value: JSONValue) -> str:
    if not isinstance(value, str):
        raise TypeError("task value must be a string")
    return value


def _int_list(value: JSONValue) -> list[int]:
    result: list[int] = []
    for item in _list(value):
        if not isinstance(item, int) or isinstance(item, bool):
            raise TypeError("task value must be an integer array")
        result.append(item)
    return result


def _json_lines(records: Iterable[Mapping[str, object]]) -> str:
    return "".join(
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n" for record in records
    )


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"


def _with_final_newline(value: str) -> str:
    return value if value.endswith("\n") else value + "\n"


CATALOG = _build_catalog()
_BY_ID = {blueprint.id: blueprint for blueprint in CATALOG}
