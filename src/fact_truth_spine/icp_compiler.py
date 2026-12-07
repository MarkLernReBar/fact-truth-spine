"""Three-layer deterministic ICP compiler (Blueprint -> Compiled Defaults -> User Overrides).

Separates configuration into three versioned, auditable layers:

1. **Blueprint**: bounded business-level Ideal Customer Profile validated
   against a strict schema (unknown fields fail closed).
2. **Compiled Defaults**: pure, deterministic compilation of a blueprint into
   scorer profile and readiness-gate rules, with per-rule field provenance.
   Recompiling an unchanged blueprint is idempotent and does not bump versions.
3. **User Overrides**: path-keyed overrides (for example
   ``"readiness_rules.icp_alignment.min_score"``) validated against the rule
   catalog so they survive blueprint edits and recompiles without being wiped.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = 1
CONFIG_VERSION = 1

LAYER_COMPILED_DEFAULT = "compiled_default"
LAYER_USER_OVERRIDE = "user_override"

STATUS_COMPILED = "compiled"
STATUS_NOT_COMPILED = "not_compiled"
STATUS_NO_BLUEPRINT = "no_blueprint"


class NoBlueprintError(RuntimeError):
    """Raised when compiling a workspace that has no ICP blueprint version."""


class BlueprintValidationError(ValueError):
    """Raised when blueprint content fails schema validation."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


class OverrideValidationError(ValueError):
    """Raised when an override set or clear payload fails catalog validation."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


BLUEPRINT_SECTIONS: list[dict[str, Any]] = [
    {
        "key": "profile",
        "label": "Profile",
        "fields": [
            {"path": "name", "label": "Blueprint name", "type": "string", "max_length": 255},
        ],
    },
    {
        "key": "firmographics",
        "label": "Firmographics",
        "fields": [
            {
                "path": "firmographics.target_industries",
                "label": "Target industries",
                "type": "string_list",
                "max_items": 50,
            },
            {
                "path": "firmographics.employee_min",
                "label": "Minimum employees",
                "type": "integer",
                "min": 0,
                "max": 1_000_000,
            },
            {
                "path": "firmographics.employee_max",
                "label": "Maximum employees",
                "type": "integer",
                "min": 0,
                "max": 1_000_000,
            },
            {
                "path": "firmographics.size_notes",
                "label": "Size notes",
                "type": "text",
                "max_length": 2000,
            },
        ],
    },
    {
        "key": "geography",
        "label": "Geography",
        "fields": [
            {
                "path": "geography.states",
                "label": "Target states",
                "type": "string_list",
                "max_items": 60,
                "item_pattern": r"^[A-Za-z]{2}$",
            },
            {
                "path": "geography.notes",
                "label": "Geography notes",
                "type": "text",
                "max_length": 2000,
            },
        ],
    },
    {
        "key": "technology",
        "label": "Technology signals",
        "fields": [
            {
                "path": "technology.platforms",
                "label": "Core platforms",
                "type": "string_list",
                "max_items": 50,
            },
            {
                "path": "technology.notes",
                "label": "Technology notes",
                "type": "text",
                "max_length": 2000,
            },
        ],
    },
    {
        "key": "signals",
        "label": "Signals and personas",
        "fields": [
            {
                "path": "growth_signals",
                "label": "Growth signals",
                "type": "text",
                "max_length": 2000,
            },
            {
                "path": "disqualifiers",
                "label": "Disqualifiers",
                "type": "string_list",
                "max_items": 50,
            },
            {
                "path": "target_personas",
                "label": "Target personas",
                "type": "string_list",
                "max_items": 50,
            },
        ],
    },
    {
        "key": "readiness",
        "label": "Readiness gate",
        "fields": [
            {
                "path": "readiness.min_score",
                "label": "Minimum ICP score",
                "type": "number",
                "min": 0,
                "max": 100,
            },
            {
                "path": "readiness.score_field",
                "label": "Score field",
                "type": "string",
                "max_length": 120,
            },
            {
                "path": "readiness.mismatch_fields",
                "label": "ICP mismatch evidence fields",
                "type": "string_list",
                "max_items": 25,
            },
            {
                "path": "readiness.blocked_values",
                "label": "Blocking values",
                "type": "string_list",
                "max_items": 25,
            },
            {
                "path": "readiness.require_evidence",
                "label": "Require ICP evidence",
                "type": "boolean",
            },
        ],
    },
]

RULE_CATALOG: dict[str, dict[str, Any]] = {
    "scorer_profile.name": {
        "group": "icp_scoring",
        "label": "Profile name",
        "value_type": "string",
        "blueprint_paths": ["name"],
    },
    "scorer_profile.target_industries": {
        "group": "icp_scoring",
        "label": "Target industries",
        "value_type": "string_list",
        "blueprint_paths": ["firmographics.target_industries"],
    },
    "scorer_profile.company_size": {
        "group": "icp_scoring",
        "label": "Company size fit",
        "value_type": "string",
        "blueprint_paths": [
            "firmographics.employee_min",
            "firmographics.employee_max",
            "firmographics.size_notes",
        ],
    },
    "scorer_profile.technology_fit": {
        "group": "icp_scoring",
        "label": "Technology fit",
        "value_type": "string",
        "blueprint_paths": ["technology.platforms", "technology.notes"],
    },
    "scorer_profile.growth_signals": {
        "group": "icp_scoring",
        "label": "Growth signals",
        "value_type": "string",
        "blueprint_paths": ["growth_signals"],
    },
    "scorer_profile.geographic_fit": {
        "group": "icp_scoring",
        "label": "Geographic fit",
        "value_type": "string",
        "blueprint_paths": ["geography.states", "geography.notes"],
    },
    "scorer_profile.disqualifiers": {
        "group": "icp_scoring",
        "label": "Disqualifiers",
        "value_type": "string_list",
        "blueprint_paths": ["disqualifiers"],
    },
    "scorer_profile.target_personas": {
        "group": "icp_scoring",
        "label": "Target personas",
        "value_type": "string_list",
        "blueprint_paths": ["target_personas"],
    },
    "readiness_rules.icp_alignment.min_score": {
        "group": "readiness",
        "label": "Minimum ICP score",
        "value_type": "number",
        "min": 0,
        "max": 100,
        "blueprint_paths": ["readiness.min_score"],
    },
    "readiness_rules.icp_alignment.score_field": {
        "group": "readiness",
        "label": "Score field",
        "value_type": "string",
        "blueprint_paths": ["readiness.score_field"],
    },
    "readiness_rules.icp_alignment.fields": {
        "group": "readiness",
        "label": "ICP mismatch evidence fields",
        "value_type": "string_list",
        "blueprint_paths": ["readiness.mismatch_fields"],
    },
    "readiness_rules.icp_alignment.blocked_values": {
        "group": "readiness",
        "label": "Blocking values",
        "value_type": "string_list",
        "blueprint_paths": ["readiness.blocked_values"],
    },
    "readiness_rules.icp_alignment.require_evidence": {
        "group": "readiness",
        "label": "Require ICP evidence",
        "value_type": "boolean",
        "blueprint_paths": ["readiness.require_evidence"],
    },
}


def _build_field_specs() -> dict[str, dict[str, Any]]:
    return {
        f["path"]: f
        for section in BLUEPRINT_SECTIONS
        for f in section["fields"]
    }


FIELD_SPECS: dict[str, dict[str, Any]] = _build_field_specs()


def _build_allowed_tree() -> dict[str, Any]:
    tree: dict[str, Any] = {}
    for path in FIELD_SPECS:
        parts = path.split(".")
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node.setdefault(parts[-1], None)
    return tree


_ALLOWED_TREE = _build_allowed_tree()


def get_nested(data: Mapping[str, Any] | None, dotted_path: str) -> Any:
    node: Any = data
    for part in dotted_path.split("."):
        if not isinstance(node, Mapping):
            return None
        node = node.get(part)
    return node


def set_nested(data: dict[str, Any], dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    node = data
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def clean_string_list(value: Any) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _validate_bounds(path: str, spec: Mapping[str, Any], value: Any) -> list[str]:
    errors: list[str] = []
    minimum = spec.get("min")
    maximum = spec.get("max")
    if minimum is not None and value < minimum:
        errors.append(f"{path}: must be >= {minimum}.")
    if maximum is not None and value > maximum:
        errors.append(f"{path}: must be <= {maximum}.")
    return errors


def _validate_scalar(path: str, spec: Mapping[str, Any], value: Any) -> list[str]:
    errors: list[str] = []
    ftype = spec["type"]
    if ftype in ("string", "text"):
        if not isinstance(value, str):
            return [f"{path}: expected a string."]
        max_len = int(spec.get("max_length", 2000))
        if len(value) > max_len:
            errors.append(f"{path}: must be at most {max_len} characters.")
    elif ftype == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return [f"{path}: expected an integer."]
        errors.extend(_validate_bounds(path, spec, value))
    elif ftype == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [f"{path}: expected a number."]
        errors.extend(_validate_bounds(path, spec, value))
    elif ftype == "boolean":
        if not isinstance(value, bool):
            return [f"{path}: expected a boolean."]
    elif ftype == "string_list":
        if not isinstance(value, list):
            return [f"{path}: expected a list of strings."]
        max_items = int(spec.get("max_items", 100))
        if len(value) > max_items:
            errors.append(f"{path}: must contain at most {max_items} items.")
        pattern = spec.get("item_pattern")
        compiled = re.compile(pattern) if pattern else None
        for idx, item in enumerate(value):
            if not isinstance(item, str):
                errors.append(f"{path}[{idx}]: expected a string.")
                continue
            if len(item) > 255:
                errors.append(f"{path}[{idx}]: must be at most 255 characters.")
            if compiled and not compiled.match(item.strip()):
                errors.append(f"{path}[{idx}]: {item!r} does not match {pattern}.")
    return errors


def _validate_node(prefix: str, allowed: Mapping[str, Any], value: Any) -> list[str]:
    if not isinstance(value, dict):
        return [f"{prefix or 'content'}: expected an object."]
    errors: list[str] = []
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in allowed:
            errors.append(f"{path}: unknown field (not part of ICP blueprint schema v1).")
            continue
        subtree = allowed[key]
        if subtree is None:
            errors.extend(_validate_scalar(path, FIELD_SPECS[path], child))
        else:
            errors.extend(_validate_node(path, subtree, child))
    return errors


def validate_blueprint_content(content: Any) -> list[str]:
    """Return a list of schema validation errors (empty when valid)."""

    if not isinstance(content, dict):
        return ["content: blueprint content must be a JSON object."]
    errors = _validate_node("", _ALLOWED_TREE, content)
    firmographics = content.get("firmographics")
    if isinstance(firmographics, dict):
        emp_min = firmographics.get("employee_min")
        emp_max = firmographics.get("employee_max")
        if (
            isinstance(emp_min, int)
            and isinstance(emp_max, int)
            and not isinstance(emp_min, bool)
            and not isinstance(emp_max, bool)
            and emp_max < emp_min
        ):
            errors.append(
                "firmographics.employee_max: must be >= firmographics.employee_min."
            )
    return errors


def validate_override_value(rule_key: str, value: Any) -> list[str]:
    """Validate one path-keyed user override against :data:`RULE_CATALOG`."""

    spec = RULE_CATALOG.get(rule_key)
    if spec is None:
        return [f"{rule_key}: unknown rule key."]
    pseudo_spec = {
        "type": spec["value_type"],
        "min": spec.get("min"),
        "max": spec.get("max"),
    }
    return _validate_scalar(rule_key, pseudo_spec, value)


def _compose(*parts: str) -> str:
    return " ".join(part.strip() for part in parts if part and part.strip())


def compile_blueprint_content(content: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministically compile a validated blueprint into rules + field provenance."""

    content_dict = dict(content)
    errors = validate_blueprint_content(content_dict)
    if errors:
        raise BlueprintValidationError(errors)

    rules: dict[str, Any] = {}
    provenance: dict[str, Any] = {}

    def emit(rule_key: str, value: Any) -> None:
        if value in (None, "", [], {}):
            return
        set_nested(rules, rule_key, value)
        fields = []
        for path in RULE_CATALOG[rule_key]["blueprint_paths"]:
            src_val = get_nested(content_dict, path)
            if src_val not in (None, "", [], {}):
                fields.append({"path": path, "value": src_val})
        provenance[rule_key] = {"source": "blueprint", "blueprint_fields": fields}

    firmo = content_dict.get("firmographics") or {}
    geo = content_dict.get("geography") or {}
    tech = content_dict.get("technology") or {}
    ready = content_dict.get("readiness") or {}

    emp_min = firmo.get("employee_min")
    emp_max = firmo.get("employee_max")
    if emp_min is not None and emp_max is not None:
        range_text = f"Organizations with {emp_min}-{emp_max} employees."
    elif emp_min is not None:
        range_text = f"Organizations with at least {emp_min} employees."
    elif emp_max is not None:
        range_text = f"Organizations with up to {emp_max} employees."
    else:
        range_text = ""
    size_text = _compose(range_text, str(firmo.get("size_notes") or ""))

    platforms = clean_string_list(tech.get("platforms"))
    tech_text = _compose(
        f"Uses or can adopt one of: {', '.join(platforms)}." if platforms else "",
        str(tech.get("notes") or ""),
    )

    states = [s.upper() for s in clean_string_list(geo.get("states"))]
    geo_text = _compose(
        f"Target states: {', '.join(states)}." if states else "",
        str(geo.get("notes") or ""),
    )

    emit("scorer_profile.name", str(content_dict.get("name") or "").strip())
    emit(
        "scorer_profile.target_industries",
        clean_string_list(firmo.get("target_industries")),
    )
    emit("scorer_profile.company_size", size_text)
    emit("scorer_profile.technology_fit", tech_text)
    emit("scorer_profile.growth_signals", str(content_dict.get("growth_signals") or "").strip())
    emit("scorer_profile.geographic_fit", geo_text)
    emit("scorer_profile.disqualifiers", clean_string_list(content_dict.get("disqualifiers")))
    emit("scorer_profile.target_personas", clean_string_list(content_dict.get("target_personas")))

    emit("readiness_rules.icp_alignment.min_score", ready.get("min_score"))
    emit("readiness_rules.icp_alignment.score_field", str(ready.get("score_field") or "").strip())
    emit(
        "readiness_rules.icp_alignment.fields",
        clean_string_list(ready.get("mismatch_fields")),
    )
    emit(
        "readiness_rules.icp_alignment.blocked_values",
        clean_string_list(ready.get("blocked_values")),
    )
    if isinstance(ready.get("require_evidence"), bool) and ready["require_evidence"]:
        emit("readiness_rules.icp_alignment.require_evidence", True)

    return {"rules": rules, "provenance": provenance}


@dataclass(frozen=True, slots=True)
class VersionedArtifact:
    """One immutable versioned artifact in the three-layer ICP state."""

    kind: str
    version: int
    label: str
    content: dict[str, Any]


@dataclass
class ThreeLayerIcpCompiler:
    """In-memory versioned manager for Blueprint, Compiled Defaults, and User Overrides."""

    workspace_id: str
    blueprints: list[VersionedArtifact] = field(default_factory=list)
    compiled_versions: list[VersionedArtifact] = field(default_factory=list)
    override_versions: list[VersionedArtifact] = field(default_factory=list)

    def latest_blueprint(self) -> VersionedArtifact | None:
        return self.blueprints[-1] if self.blueprints else None

    def latest_compiled(self) -> VersionedArtifact | None:
        return self.compiled_versions[-1] if self.compiled_versions else None

    def current_overrides(self) -> dict[str, Any]:
        if not self.override_versions:
            return {}
        return dict(self.override_versions[-1].content.get("overrides") or {})

    def save_blueprint(
        self,
        content: Mapping[str, Any],
        *,
        label: str = "",
    ) -> VersionedArtifact:
        payload = deepcopy(dict(content))
        errors = validate_blueprint_content(payload)
        if errors:
            raise BlueprintValidationError(errors)
        version = len(self.blueprints) + 1
        artifact = VersionedArtifact(
            kind="icp_blueprint",
            version=version,
            label=label or str(payload.get("name") or f"ICP blueprint v{version}"),
            content=payload,
        )
        self.blueprints.append(artifact)
        return artifact

    def compile(self) -> tuple[VersionedArtifact, bool]:
        """Compile the latest blueprint idempotently. Returns ``(artifact, created)``."""

        bp = self.latest_blueprint()
        if bp is None:
            raise NoBlueprintError("Workspace has no ICP blueprint.")
        compiled = compile_blueprint_content(bp.content)
        content = {
            "config_version": CONFIG_VERSION,
            "schema_version": SCHEMA_VERSION,
            "blueprint_version": bp.version,
            "rules": compiled["rules"],
            "provenance": compiled["provenance"],
        }
        existing = self.latest_compiled()
        if existing is not None and existing.content == content:
            return existing, False
        version = len(self.compiled_versions) + 1
        artifact = VersionedArtifact(
            kind="icp_compiled_rules",
            version=version,
            label=f"Compiled ICP rules (blueprint v{bp.version})",
            content=content,
        )
        self.compiled_versions.append(artifact)
        return artifact, True

    def update_overrides(
        self,
        *,
        set_values: Mapping[str, Any] | None = None,
        clear_keys: Sequence[str] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Set or clear path-keyed overrides idempotently. Returns ``(overrides, changed)``."""

        errors: list[str] = []
        to_set = dict(set_values or {})
        to_clear = list(clear_keys or ())
        for rule_key, val in to_set.items():
            errors.extend(validate_override_value(str(rule_key), val))
        for rule_key in to_clear:
            if str(rule_key) not in RULE_CATALOG:
                errors.append(f"clear: unknown rule key {rule_key!r}.")
        if errors:
            raise OverrideValidationError(errors)

        current = self.current_overrides()
        updated = dict(current)
        for rule_key, val in to_set.items():
            updated[str(rule_key)] = deepcopy(val)
        for rule_key in to_clear:
            updated.pop(str(rule_key), None)
        if updated == current:
            return updated, False

        version = len(self.override_versions) + 1
        self.override_versions.append(
            VersionedArtifact(
                kind="icp_rule_overrides",
                version=version,
                label=f"ICP rule overrides v{version}",
                content={"config_version": CONFIG_VERSION, "overrides": deepcopy(updated)},
            )
        )
        return updated, True

    def effective_config(self) -> dict[str, Any] | None:
        """Overlay surviving user overrides onto the latest compiled defaults."""

        compiled = self.latest_compiled()
        if compiled is None:
            return None
        effective = deepcopy(compiled.content.get("rules") or {})
        for rule_key, value in self.current_overrides().items():
            set_nested(effective, rule_key, deepcopy(value))
        return effective

    def rules_preview(self) -> dict[str, Any]:
        """Return an inspectable 3-layer attribution preview across every rule key."""

        bp = self.latest_blueprint()
        overrides = self.current_overrides()
        if bp is None:
            return {
                "status": STATUS_NO_BLUEPRINT,
                "workspace_id": self.workspace_id,
                "blueprint_version": None,
                "compiled_version": None,
                "stale": False,
                "rules": [],
                "effective_config": {},
                "overrides": overrides,
            }
        compiled = self.latest_compiled()
        if compiled is None:
            return {
                "status": STATUS_NOT_COMPILED,
                "workspace_id": self.workspace_id,
                "blueprint_version": bp.version,
                "compiled_version": None,
                "stale": True,
                "rules": [],
                "effective_config": {},
                "overrides": overrides,
            }

        compiled_rules = compiled.content.get("rules") or {}
        compiled_prov = compiled.content.get("provenance") or {}
        listing: list[dict[str, Any]] = []
        for rule_key, spec in RULE_CATALOG.items():
            compiled_val = get_nested(compiled_rules, rule_key)
            overridden = rule_key in overrides
            if compiled_val is None and not overridden:
                continue
            provenance = compiled_prov.get(rule_key) or {
                "source": "user" if overridden else "blueprint",
                "blueprint_fields": [],
            }
            listing.append(
                {
                    "key": rule_key,
                    "group": spec["group"],
                    "label": spec["label"],
                    "value": overrides[rule_key] if overridden else compiled_val,
                    "compiled_value": compiled_val,
                    "layer": LAYER_USER_OVERRIDE if overridden else LAYER_COMPILED_DEFAULT,
                    "provenance": provenance,
                }
            )
        return {
            "status": STATUS_COMPILED,
            "workspace_id": self.workspace_id,
            "blueprint_version": bp.version,
            "compiled_version": compiled.version,
            "stale": compiled.content.get("blueprint_version") != bp.version,
            "rules": listing,
            "effective_config": self.effective_config() or {},
            "overrides": overrides,
        }
