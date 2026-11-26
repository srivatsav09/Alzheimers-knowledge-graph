#!/usr/bin/env python3
"""Apply documented high-confidence policies to paragraph-review conflicts.

The program accepts exact two-model agreements, resolves only conflicts covered
by an explicit policy rule, resolves metadata-only ID disagreements when one
candidate supplies the sole non-UNRESOLVED ID, and leaves everything else for
context-dependent adjudication. It never mutates either reviewer CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    if not rows and not fieldnames:
        raise ValueError(f"Empty CSV requires explicit fieldnames: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group_key(row: dict[str, str]) -> tuple[str, int, int]:
    return row["paragraph_id"], int(row["start_char"]), int(row["end_char"])


def candidates(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        for reviewer in ("gpt", "claude"):
            fine_type = row.get(f"{reviewer}_fine_type", "").strip()
            if not fine_type:
                continue
            candidate = {
                "reviewer": reviewer,
                "text": row["entity_text"],
                "broad_type": row["broad_type"],
                "fine_type": fine_type,
                "concept_id": row.get(f"{reviewer}_concept_id", "").strip(),
                "source": row.get(f"{reviewer}_source", "").strip(),
            }
            key = tuple(candidate.values())
            if key not in seen:
                output.append(candidate)
                seen.add(key)
    return output


def load_rules(
    path: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, int, int], dict[str, Any]],
    dict[str, Any],
]:
    policy = json.loads(path.read_text(encoding="utf-8"))
    by_surface: dict[str, dict[str, Any]] = {}
    for rule in policy.get("rules", []):
        for surface in rule.get("surfaces", []):
            key = str(surface).casefold()
            if key in by_surface:
                raise ValueError(f"Surface appears in multiple policy rules: {surface}")
            by_surface[key] = rule
    overrides: dict[tuple[str, int, int], dict[str, Any]] = {}
    for override in policy.get("overrides", []):
        key = (
            str(override["paragraph_id"]),
            int(override["start_char"]),
            int(override["end_char"]),
        )
        if key in overrides:
            raise ValueError(f"Duplicate explicit override: {key}")
        overrides[key] = override
    return by_surface, overrides, policy


def preferred_id(
    items: list[dict[str, str]], broad_type: str, fine_type: str
) -> str:
    ids = {
        item["concept_id"]
        for item in items
        if item["broad_type"] == broad_type
        and item["fine_type"] == fine_type
        and item["concept_id"]
        and item["concept_id"] != "UNRESOLVED"
    }
    return next(iter(ids)) if len(ids) == 1 else "UNRESOLVED"


def resolved_source(
    items: list[dict[str, str]],
    broad_type: str,
    fine_type: str,
    concept_id: str,
) -> str:
    """Return provenance compatible with the exhaustive-review schema."""
    exact_sources = {
        item["source"]
        for item in items
        if item["broad_type"] == broad_type
        and item["fine_type"] == fine_type
        and item["concept_id"] == concept_id
        and item["source"]
    }
    for source in ("accepted_suggestion", "modified_suggestion", "added_missed"):
        if source in exact_sources:
            return source
    if any(
        item["source"] in {"accepted_suggestion", "modified_suggestion"}
        for item in items
    ):
        return "modified_suggestion"
    return "added_missed"


def entity_row(
    base: dict[str, str],
    broad_type: str,
    fine_type: str,
    concept_id: str,
    method: str,
    rule_id: str,
    rationale: str,
    source: str,
    *,
    text: str | None = None,
    start_char: int | None = None,
    end_char: int | None = None,
) -> dict[str, Any]:
    return {
        "paragraph_id": base["paragraph_id"],
        "document_id": base["document_id"],
        "entity_text": text if text is not None else base["entity_text"],
        "start_char": start_char if start_char is not None else int(base["start_char"]),
        "end_char": end_char if end_char is not None else int(base["end_char"]),
        "broad_type": broad_type,
        "fine_type": fine_type,
        "concept_id": concept_id,
        "source": source,
        "resolution_method": method,
        "policy_rule_id": rule_id,
        "rationale": rationale,
    }


def resolve_group(
    rows: list[dict[str, str]],
    rules: dict[str, dict[str, Any]],
    overrides: dict[tuple[str, int, int], dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    base = rows[0]
    items = candidates(rows)
    statuses = {row["comparison_status"] for row in rows}

    override = overrides.get(group_key(base))
    if override:
        decision = str(override["decision"])
        if decision == "reject":
            return "reject", {
                "resolution_method": "explicit_context_override",
                "policy_rule_id": override["rule_id"],
                "rationale": override["rationale"],
            }
        if decision not in {"accept", "modify"}:
            raise ValueError(f"Unsupported override decision: {decision}")
        start = int(override.get("replacement_start_char", base["start_char"]))
        end = int(override.get("replacement_end_char", base["end_char"]))
        text = str(override.get("replacement_text", base["entity_text"]))
        actual = base["context"][start:end]
        if actual != text:
            raise ValueError(
                f"Override text mismatch for {group_key(base)}: "
                f"expected {text!r}, found {actual!r}"
            )
        return "accept", entity_row(
            base,
            str(override["broad_type"]),
            str(override["fine_type"]),
            str(override.get("concept_id", "UNRESOLVED")),
            "explicit_context_override",
            str(override["rule_id"]),
            str(override["rationale"]),
            resolved_source(
                items,
                str(override["broad_type"]),
                str(override["fine_type"]),
                str(override.get("concept_id", "UNRESOLVED")),
            ),
            text=text,
            start_char=start,
            end_char=end,
        )

    if statuses == {"exact_metadata_agreement"}:
        item = items[0]
        return "accept", entity_row(
            base,
            item["broad_type"],
            item["fine_type"],
            item["concept_id"],
            "two_model_exact_agreement",
            "",
            "Both reviewers returned the same boundary, type, and concept ID.",
            resolved_source(
                items, item["broad_type"], item["fine_type"], item["concept_id"]
            ),
        )

    rule = rules.get(base["entity_text"].casefold())
    if rule:
        if rule["decision"] == "reject":
            return "reject", {
                "resolution_method": "documented_surface_policy",
                "policy_rule_id": rule["rule_id"],
                "rationale": rule["rationale"],
            }
        broad_type = rule["broad_type"]
        fine_type = rule["fine_type"]
        concept_id = preferred_id(items, broad_type, fine_type)
        return "accept", entity_row(
            base,
            broad_type,
            fine_type,
            concept_id,
            "documented_surface_policy",
            rule["rule_id"],
            rule["rationale"],
            resolved_source(items, broad_type, fine_type, concept_id),
        )

    type_pairs = {(item["broad_type"], item["fine_type"]) for item in items}
    if len(type_pairs) == 1:
        broad_type, fine_type = next(iter(type_pairs))
        non_unresolved = {
            item["concept_id"]
            for item in items
            if item["concept_id"] and item["concept_id"] != "UNRESOLVED"
        }
        if len(non_unresolved) == 1:
            return "accept", entity_row(
                base,
                broad_type,
                fine_type,
                next(iter(non_unresolved)),
                "metadata_only_single_supplied_id",
                "AUTO_ID_01",
                "Reviewers agree on boundary and type; one supplied the sole exact candidate ID.",
                resolved_source(
                    items, broad_type, fine_type, next(iter(non_unresolved))
                ),
            )

    return "unresolved", {
        "candidate_json": json.dumps(items, ensure_ascii=False, sort_keys=True),
        "comparison_statuses": "|".join(sorted(statuses)),
        "context": base["context"],
    }


def apply_policy(
    comparison_rows: list[dict[str, str]], policy_path: Path | list[Path]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    policy_paths = [policy_path] if isinstance(policy_path, Path) else policy_path
    rules: dict[str, dict[str, Any]] = {}
    overrides: dict[tuple[str, int, int], dict[str, Any]] = {}
    policies: list[dict[str, Any]] = []
    for path in policy_paths:
        file_rules, file_overrides, policy = load_rules(path)
        duplicate_surfaces = sorted(set(rules) & set(file_rules))
        if duplicate_surfaces:
            raise ValueError(
                "Surfaces appear in multiple policy files: "
                + ", ".join(duplicate_surfaces)
            )
        duplicate_overrides = sorted(set(overrides) & set(file_overrides))
        if duplicate_overrides:
            raise ValueError(
                "Overrides appear in multiple policy files: "
                + ", ".join(str(item) for item in duplicate_overrides)
            )
        rules.update(file_rules)
        overrides.update(file_overrides)
        policies.append(policy)
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in comparison_rows:
        grouped[group_key(row)].append(row)

    resolutions: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    rule_counts: Counter[str] = Counter()

    for key in sorted(grouped):
        rows = grouped[key]
        base = rows[0]
        decision, detail = resolve_group(rows, rules, overrides)
        counts[decision] += 1
        rule_id = str(detail.get("policy_rule_id", ""))
        if rule_id:
            rule_counts[rule_id] += 1
        resolution = {
            "paragraph_id": base["paragraph_id"],
            "document_id": base["document_id"],
            "entity_text": base["entity_text"],
            "start_char": int(base["start_char"]),
            "end_char": int(base["end_char"]),
            "decision": decision,
            "resolution_method": detail.get("resolution_method", "unresolved"),
            "policy_rule_id": rule_id,
            "rationale": detail.get("rationale", "Context-dependent adjudication required."),
            "candidate_json": json.dumps(
                candidates(rows), ensure_ascii=False, sort_keys=True
            ),
            "context": base["context"],
        }
        resolutions.append(resolution)
        if decision == "accept":
            accepted.append(detail)
        elif decision == "unresolved":
            remaining.append(resolution)

    summary = {
        "generated_at": utc_now(),
        "policy_name": " + ".join(
            str(policy.get("policy_name") or "unnamed_policy")
            for policy in policies
        ),
        "boundary_groups": len(grouped),
        "accepted_entity_groups": counts["accept"],
        "rejected_entity_groups": counts["reject"],
        "remaining_conflict_groups": counts["unresolved"],
        "resolution_counts": dict(sorted(counts.items())),
        "rule_counts": dict(sorted(rule_counts.items())),
        "training_readiness": (
            "not_ready" if counts["unresolved"] else "policy_adjudication_complete"
        ),
    }
    return resolutions, accepted, remaining, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--policy", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in (args.comparison, *args.policy):
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")
    resolutions, accepted, remaining, summary = apply_policy(
        load_csv(args.comparison), args.policy
    )
    output_dir = args.output_dir.resolve()
    write_csv(output_dir / "policy_resolutions.csv", resolutions)
    write_csv(output_dir / "policy_resolved_entities.csv", accepted)
    write_csv(
        output_dir / "remaining_conflicts.csv",
        remaining,
        fieldnames=list(resolutions[0]),
    )
    (output_dir / "policy_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
