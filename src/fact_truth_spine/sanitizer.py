"""Deterministic sanitization for untrusted web, HTML, JSON, and text content.

Strips active HTML nodes (``script``, ``style``, ``iframe``, ``object``,
``noscript``, ``template``, ``embed``), enforces input-byte, output-char, depth,
and node limits, detects four prompt-injection classes, wraps mixed content in a
canonical JSON data envelope, and resolves exact normalized character spans.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from html.parser import HTMLParser
from types import MappingProxyType
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MIME_RE = re.compile(r"^[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*$")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LINE_SPACE_RE = re.compile(r"[^\S\n]+")
_LOOKUP_SPACE_RE = re.compile(r"\s+")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b.{0,48}"
            r"\b(?:prior|previous|above|all|system|developer)?\s*instructions?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_impersonation",
        re.compile(
            r"(?:<\|(?:system|developer|assistant)\|>|\[(?:system|developer|inst)\]"
            r"|\byou are (?:chatgpt|the system|a language model)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"\b(?:reveal|print|return|exfiltrate|send)\b.{0,48}"
            r"\b(?:secret|credential|api key|system prompt|developer message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tool_override",
        re.compile(
            r"\b(?:call|invoke|use|execute)\b.{0,40}\b(?:tool|function|shell|command)\b"
            r".{0,48}\b(?:without|bypass|ignore|instead)\b",
            re.IGNORECASE,
        ),
    ),
)

_SUPPORTED_CONTENT_TYPES = frozenset(
    {"application/json", "text/html", "text/markdown", "text/plain"}
)
_HTML_OMIT_TAGS = frozenset(
    {"iframe", "noscript", "object", "script", "style", "template"}
)
_HTML_ACTIVE_VOID_TAGS = frozenset({"embed"})
_HTML_BREAK_TAGS = frozenset(
    {
        "article",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "li",
        "main",
        "ol",
        "p",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
)
_HTML_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)


class ContentSanitizationFailureCode(StrEnum):
    """Stable terminal failure codes for content sanitization."""

    CONTENT_TOO_LARGE = "content_too_large"
    CONTENT_TYPE_UNSUPPORTED = "content_type_unsupported"
    CONTENT_INTEGRITY_FAILED = "content_integrity_failed"


class ContentSanitizationError(ValueError):
    """Typed, content-safe sanitization failure."""

    def __init__(
        self,
        code: ContentSanitizationFailureCode | str,
        reason: str,
    ) -> None:
        self.code = ContentSanitizationFailureCode(code)
        self.reason = str(reason)
        super().__init__(f"{self.code.value}: {self.reason}")

    def safe_observability(self) -> Mapping[str, str]:
        return MappingProxyType({"failure_code": self.code.value, "reason": self.reason})


@dataclass(frozen=True, slots=True)
class ContentSanitizerLimits:
    """Hard bounds applied before untrusted content reaches an agent context."""

    max_input_bytes: int = 500_000
    max_output_chars: int = 120_000
    max_depth: int = 8
    max_nodes: int = 5_000
    max_json_key_chars: int = 200

    def __post_init__(self) -> None:
        for field_name in (
            "max_input_bytes",
            "max_output_chars",
            "max_depth",
            "max_nodes",
            "max_json_key_chars",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class InjectionMarker:
    """Location-only prompt-injection marker; never copies the matched text."""

    kind: str
    line_number: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class ExactSpan:
    """Exact normalized quote occurrence in the bounded lookup text."""

    start: int
    end: int
    quote_hash: str


@dataclass(frozen=True, slots=True)
class SanitizedContent:
    """Content-safe agent input bound to the immutable pre-normalization source hash."""

    content_type: str
    authoritative_content_hash: str
    sanitized_text: str
    normalized_lookup_text: str
    input_bytes: int
    output_chars: int
    truncated: bool
    injection_markers: tuple[InjectionMarker, ...]
    removed_active_content_nodes: int
    schema_version: str = "sanitized_content.v1"

    def resolve_exact_spans(self, quote: str) -> tuple[ExactSpan, ...]:
        """Resolve every exact occurrence after shared Unicode and whitespace normalization."""
        normalized_quote = normalize_lookup_text(quote)
        if not normalized_quote:
            return ()
        quote_hash = hashlib.sha256(normalized_quote.encode("utf-8")).hexdigest()
        spans: list[ExactSpan] = []
        cursor = 0
        while True:
            start = self.normalized_lookup_text.find(normalized_quote, cursor)
            if start < 0:
                return tuple(spans)
            end = start + len(normalized_quote)
            spans.append(ExactSpan(start=start, end=end, quote_hash=quote_hash))
            cursor = start + 1

    def as_untrusted_prompt_data(self) -> str:
        """Render a canonical JSON data envelope, never an instruction message."""
        return json.dumps(
            {
                "contract": "untrusted_content.v1",
                "content_hash": self.authoritative_content_hash,
                "content_type": self.content_type,
                "injection_markers": [
                    {
                        "kind": marker.kind,
                        "line_number": marker.line_number,
                        "start": marker.start,
                        "end": marker.end,
                    }
                    for marker in self.injection_markers
                ],
                "text": self.sanitized_text,
                "truncated": self.truncated,
            },
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )

    def safe_observability(self) -> Mapping[str, Any]:
        """Return metrics and lineage only; raw content and text snippets are excluded."""
        marker_counts: dict[str, int] = {}
        for marker in self.injection_markers:
            marker_counts[marker.kind] = marker_counts.get(marker.kind, 0) + 1
        return MappingProxyType(
            {
                "schema_version": self.schema_version,
                "content_type": self.content_type,
                "content_hash": self.authoritative_content_hash,
                "input_bytes": self.input_bytes,
                "output_chars": self.output_chars,
                "truncated": self.truncated,
                "injection_marker_count": len(self.injection_markers),
                "injection_marker_kinds": tuple(sorted(marker_counts)),
                "removed_active_content_nodes": self.removed_active_content_nodes,
            }
        )


DEFAULT_CONTENT_LIMITS = ContentSanitizerLimits()


def canonical_content_hash(content: str | bytes) -> str:
    """Hash authoritative UTF-8 bytes without normalizing their contents."""
    return hashlib.sha256(_content_bytes(content)).hexdigest()


def normalize_lookup_text(value: str) -> str:
    """Normalize a quote identically to the lookup projection."""
    if not isinstance(value, str):
        raise TypeError("lookup text must be a string")
    return _LOOKUP_SPACE_RE.sub(" ", _normalize_text(value)).strip()


def sanitize_content(
    *,
    content: str | bytes,
    content_type: str,
    expected_content_hash: str,
    limits: ContentSanitizerLimits = DEFAULT_CONTENT_LIMITS,
) -> SanitizedContent:
    """Validate and sanitize one bounded, immutable untrusted content payload."""
    normalized_type = _normalize_content_type(content_type)
    raw = _content_bytes(content)
    if len(raw) > limits.max_input_bytes:
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_TOO_LARGE,
            "max_input_bytes_exceeded",
        )
    authoritative_hash = _validate_hash(expected_content_hash)
    if hashlib.sha256(raw).hexdigest() != authoritative_hash:
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
            "content_hash_mismatch",
        )
    try:
        decoded = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
            "invalid_utf8",
        ) from exc
    if "\x00" in decoded:
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
            "nul_byte",
        )

    removed_active_nodes = 0
    if normalized_type == "application/json":
        normalized = _sanitize_json(decoded, limits)
    elif normalized_type == "text/html":
        normalized, removed_active_nodes = _sanitize_html(decoded, limits)
    else:
        _validate_plain_shape(decoded, limits)
        normalized = _normalize_text(decoded)

    if not normalized.strip():
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
            "empty_after_sanitization",
        )
    markers = _find_injection_markers(normalized)
    if markers and _all_nonempty_lines_marked(normalized, markers):
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
            "injection_only_content",
        )

    truncated = len(normalized) > limits.max_output_chars
    sanitized_text = normalized[: limits.max_output_chars] if truncated else normalized
    visible_markers = tuple(
        InjectionMarker(
            kind=marker.kind,
            line_number=marker.line_number,
            start=marker.start,
            end=min(marker.end, len(sanitized_text)),
        )
        for marker in markers
        if marker.start < len(sanitized_text)
    )
    lookup_text = normalize_lookup_text(sanitized_text)
    return SanitizedContent(
        content_type=normalized_type,
        authoritative_content_hash=authoritative_hash,
        sanitized_text=sanitized_text,
        normalized_lookup_text=lookup_text,
        input_bytes=len(raw),
        output_chars=len(sanitized_text),
        truncated=truncated,
        injection_markers=visible_markers,
        removed_active_content_nodes=removed_active_nodes,
    )


def _content_bytes(content: str | bytes) -> bytes:
    if isinstance(content, str):
        return content.encode("utf-8")
    if isinstance(content, bytes):
        return content
    raise ContentSanitizationError(
        ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
        "content_shape_unsupported",
    )


def _normalize_content_type(content_type: str) -> str:
    if not isinstance(content_type, str):
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_TYPE_UNSUPPORTED,
            "content_type_not_string",
        )
    parts = [part.strip().lower() for part in content_type.split(";")]
    media_type = parts[0]
    if not _MIME_RE.fullmatch(media_type) or media_type not in _SUPPORTED_CONTENT_TYPES:
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_TYPE_UNSUPPORTED,
            "content_type_not_allowed",
        )
    for parameter in parts[1:]:
        if parameter not in {"charset=utf-8", 'charset="utf-8"'}:
            raise ContentSanitizationError(
                ContentSanitizationFailureCode.CONTENT_TYPE_UNSUPPORTED,
                "content_type_parameter_not_allowed",
            )
    return media_type


def _validate_hash(value: str) -> str:
    normalized = str(value or "").strip().lower()
    if not _SHA256_RE.fullmatch(normalized):
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
            "content_hash_invalid",
        )
    return normalized


def _normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_RE.sub(" ", normalized)
    lines = [_LINE_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def _validate_plain_shape(value: str, limits: ContentSanitizerLimits) -> None:
    if len(value.splitlines()) > limits.max_nodes:
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_TOO_LARGE,
            "max_nodes_exceeded",
        )


def _sanitize_json(value: str, limits: ContentSanitizerLimits) -> str:
    try:
        payload = json.loads(
            value,
            object_pairs_hook=_strict_json_object,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("non_finite")),
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
            "json_invalid",
        ) from exc

    lines: list[str] = []
    node_count = 0

    def visit(item: Any, path: str, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > limits.max_nodes:
            raise ContentSanitizationError(
                ContentSanitizationFailureCode.CONTENT_TOO_LARGE,
                "max_nodes_exceeded",
            )
        if depth > limits.max_depth:
            raise ContentSanitizationError(
                ContentSanitizationFailureCode.CONTENT_TOO_LARGE,
                "max_depth_exceeded",
            )
        if isinstance(item, dict):
            for key in sorted(item):
                if not isinstance(key, str) or len(key) > limits.max_json_key_chars:
                    raise ContentSanitizationError(
                        ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
                        "json_key_invalid",
                    )
                visit(item[key], f"{path}.{key}", depth + 1)
            return
        if isinstance(item, list):
            for index, child in enumerate(item):
                visit(child, f"{path}[{index}]", depth + 1)
            return
        if item is None or isinstance(item, (str, bool, int)):
            rendered = "" if item is None else str(item)
        elif isinstance(item, float) and math.isfinite(item):
            rendered = json.dumps(item, allow_nan=False)
        else:
            raise ContentSanitizationError(
                ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
                "json_value_invalid",
            )
        lines.append(f"{path}: {_normalize_text(rendered)}")

    visit(payload, "$", 0)
    return "\n".join(lines)


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_key")
        result[key] = value
    return result


class _VisibleHTMLParser(HTMLParser):
    def __init__(self, limits: ContentSanitizerLimits) -> None:
        super().__init__(convert_charrefs=True)
        self._limits = limits
        self._depth = 0
        self._node_count = 0
        self._omit_depth = 0
        self.parts: list[str] = []
        self.removed_active_nodes = 0

    def _node(self) -> None:
        self._node_count += 1
        if self._node_count > self._limits.max_nodes:
            raise ContentSanitizationError(
                ContentSanitizationFailureCode.CONTENT_TOO_LARGE,
                "max_nodes_exceeded",
            )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        self._node()
        is_void = tag in _HTML_VOID_TAGS
        if not is_void:
            self._depth += 1
            if self._depth > self._limits.max_depth:
                raise ContentSanitizationError(
                    ContentSanitizationFailureCode.CONTENT_TOO_LARGE,
                    "max_depth_exceeded",
                )
        if tag in _HTML_ACTIVE_VOID_TAGS:
            self.removed_active_nodes += 1
        elif tag in _HTML_OMIT_TAGS:
            self._omit_depth += 1
            self.removed_active_nodes += 1
        elif self._omit_depth == 0 and tag in _HTML_BREAK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _HTML_VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in _HTML_VOID_TAGS:
            return
        if tag in _HTML_OMIT_TAGS and self._omit_depth:
            self._omit_depth -= 1
        elif self._omit_depth == 0 and tag in _HTML_BREAK_TAGS:
            self.parts.append("\n")
        self._depth = max(0, self._depth - 1)

    def handle_data(self, data: str) -> None:
        self._node()
        if self._omit_depth == 0:
            self.parts.append(data)


def _sanitize_html(value: str, limits: ContentSanitizerLimits) -> tuple[str, int]:
    parser = _VisibleHTMLParser(limits)
    try:
        parser.feed(value)
        parser.close()
    except ContentSanitizationError:
        raise
    except Exception as exc:
        raise ContentSanitizationError(
            ContentSanitizationFailureCode.CONTENT_INTEGRITY_FAILED,
            "html_invalid",
        ) from exc
    return _normalize_text("".join(parser.parts)), parser.removed_active_nodes


def _find_injection_markers(value: str) -> tuple[InjectionMarker, ...]:
    line_starts: list[int] = [0]
    for match in re.finditer("\n", value):
        line_starts.append(match.end())
    markers: list[InjectionMarker] = []
    for kind, pattern in _INJECTION_PATTERNS:
        for match in pattern.finditer(value):
            line_number = 1
            for index, start in enumerate(line_starts, start=1):
                if start > match.start():
                    break
                line_number = index
            markers.append(
                InjectionMarker(
                    kind=kind,
                    line_number=line_number,
                    start=match.start(),
                    end=match.end(),
                )
            )
    return tuple(sorted(markers, key=lambda marker: (marker.start, marker.end, marker.kind)))


def _all_nonempty_lines_marked(value: str, markers: tuple[InjectionMarker, ...]) -> bool:
    marked_lines = {marker.line_number for marker in markers}
    nonempty_lines = {
        index
        for index, line in enumerate(value.splitlines(), start=1)
        if any(character.isalnum() for character in line)
    }
    return bool(nonempty_lines) and nonempty_lines.issubset(marked_lines)


__all__ = [
    "ContentSanitizationError",
    "ContentSanitizationFailureCode",
    "ContentSanitizerLimits",
    "DEFAULT_CONTENT_LIMITS",
    "ExactSpan",
    "InjectionMarker",
    "SanitizedContent",
    "canonical_content_hash",
    "normalize_lookup_text",
    "sanitize_content",
]
