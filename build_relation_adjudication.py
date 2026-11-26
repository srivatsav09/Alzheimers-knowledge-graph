#!/usr/bin/env python3
"""Route Claude/GPT relation disagreements to cross-verification or human review.

* Pair labelled by only one reviewer  -> the OTHER reviewer verifies each proposal.
* Pair labelled by both, differently -> human conflict sheet (CSV).
* Identical labels                    -> agreed; no further review.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from compare_relation_reviews import load_packets, load_review_dir

POLICIES = """\
## Adjudication policies (apply these in addition to the guidelines)

P1. `measures` applies only when the sentence states what the test or method measures,
    quantifies, or visualizes ("amyloid PET was used to quantify Aβ deposition").
    A sentence that only says a test was performed ("participants underwent MRI and PET")
    has no `measures` relation.
P2. If the sentence uses causal wording ("caused by", "causing", "leads to", "results in",
    "induces"), use `causes` or `contributes_to`, not `associated_with`.
P3. Judge only what this sentence states. Do not use other sentences or background knowledge.
"""


def relation_key(relation: dict[str, Any]) -> tuple[str, str, str]:
    return relation["predicate"], relation["subject_id"], relation["object_id"]


def pair_of(relation: dict[str, Any]) -> tuple[str, str]:
    return tuple(sorted((relation["subject_id"], relation["object_id"]), key=lambda x: int(x[1:])))


def render_verification_packet(packet_id: str, verifier: str, items: list[dict[str, Any]], guidelines: str) -> str:
    lines = [
        f"# Relation verification packet `{packet_id}`",
        "",
        "Another annotator proposed each relation below. Decide for each one whether it is",
        "correct under the guidelines and policies. Be strict: accept only what the sentence states.",
        "",
        "## Guidelines",
        "",
        guidelines.strip(),
        "",
        POLICIES,
        "## Items",
    ]
    for item in items:
        lines += [
            "",
            f"### item `{item['item_id']}`",
            "",
            f"Sentence: {item['sentence']}",
            "",
            "Entities in this sentence:",
            *[f"- `{e['entity_id']}` [{e['broad_type']}] \"{e['text']}\"" for e in item["sentence_entities"]],
            "",
            f"Proposed: `{item['subject_id']}` \"{item['subject_text']}\" **{item['predicate']}** "
            f"`{item['object_id']}` \"{item['object_text']}\" (polarity={item['polarity']}, certainty={item['certainty']})",
        ]
    lines += [
        "",
        "## Output",
        "",
        "Return only JSON:",
        "",
        "```json",
        "{",
        f'  "packet_id": "{packet_id}",',
        f'  "verifier": "{verifier}",',
        '  "decisions": [',
        '    {"item_id": "...", "decision": "accept | reject | modify",',
        '     "predicate": "only if modify", "subject": "only if modify", "object": "only if modify",',
        '     "polarity": "only if modify", "certainty": "only if modify", "reason": "short"}',
        "  ]",
        "}",
        "```",
        "",
        "Give exactly one decision per item. `modify` means a relation exists between these two",
        "entities but with a different predicate, direction, polarity, or certainty.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=Path, required=True)
    parser.add_argument("--claude", type=Path, required=True)
    parser.add_argument("--gpt", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument(
        "--guidelines", type=Path, default=Path(__file__).with_name("RELATION_ANNOTATION_GUIDELINES_V1.md")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--items-per-packet", type=int, default=40)
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    guidelines = args.guidelines.read_text(encoding="utf-8")
    paragraphs = load_packets(args.packets)
    reviews = {
        "claude": load_review_dir(args.claude, paragraphs, schema, Counter()),
        "gpt": load_review_dir(args.gpt, paragraphs, schema, Counter()),
    }

    agreed: list[dict[str, Any]] = []
    to_verify: dict[str, list[dict[str, Any]]] = {"gpt": [], "claude": []}  # verifier -> items
    conflicts: list[dict[str, Any]] = []
    for paragraph_id, paragraph in paragraphs.items():
        entities = {e["entity_id"]: e for e in paragraph["entities"]}
        sentences = {s["sentence_id"]: s for s in paragraph["sentences"]}
        by_pair: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
        for name in ("claude", "gpt"):
            for relation in reviews[name].get(paragraph_id, []):
                by_pair.setdefault(pair_of(relation), {"claude": [], "gpt": []})[name].append(relation)
        for pair, votes in sorted(by_pair.items()):
            claude_keys = {relation_key(r) for r in votes["claude"]}
            gpt_keys = {relation_key(r) for r in votes["gpt"]}
            base = {"packet_id": paragraph["packet_id"], "document_id": paragraph["document_id"], "paragraph_id": paragraph_id}
            if claude_keys == gpt_keys:
                for relation in votes["claude"]:
                    agreed.append({**base, **relation, "adjudication": "claude_gpt_agree"})
                continue
            if not votes["gpt"] or not votes["claude"]:
                proposer = "claude" if votes["claude"] else "gpt"
                verifier = "gpt" if proposer == "claude" else "claude"
                for relation in votes[proposer]:
                    sentence = sentences[relation["sentence_id"]]
                    to_verify[verifier].append(
                        {
                            **base,
                            "item_id": f"{verifier[0]}v{len(to_verify[verifier]) + 1:03d}",
                            "proposer": proposer,
                            "sentence_id": relation["sentence_id"],
                            "sentence": sentence["text"],
                            "sentence_entities": [
                                {k: entities[eid][k] for k in ("entity_id", "broad_type", "text")}
                                for eid in sentence["entity_ids"]
                            ],
                            "subject_id": relation["subject_id"],
                            "subject_text": relation["subject"]["text"],
                            "object_id": relation["object_id"],
                            "object_text": relation["object"]["text"],
                            "predicate": relation["predicate"],
                            "polarity": relation["polarity"],
                            "certainty": relation["certainty"],
                            "evidence": relation["evidence"],
                        }
                    )
                continue
            sentence_id = (votes["claude"] or votes["gpt"])[0]["sentence_id"]
            describe = lambda rels: " ; ".join(
                f"{r['subject_id']} -{r['predicate']}-> {r['object_id']} [{r['polarity']}/{r['certainty']}]" for r in rels
            )
            conflicts.append(
                {
                    **base,
                    "conflict_id": f"cf{len(conflicts) + 1:03d}",
                    "sentence_id": sentence_id,
                    "sentence": sentences[sentence_id]["text"],
                    "entity_a": f"{pair[0]} \"{entities[pair[0]]['text']}\" [{entities[pair[0]]['broad_type']}]",
                    "entity_b": f"{pair[1]} \"{entities[pair[1]]['text']}\" [{entities[pair[1]]['broad_type']}]",
                    "option_C_claude": describe(votes["claude"]),
                    "option_G_gpt": describe(votes["gpt"]),
                    "decision": "",
                    "custom_relation": "",
                    "note": "",
                }
            )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreed_relations.json").write_text(json.dumps(agreed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest: dict[str, Any] = {"agreed_relations": len(agreed), "verification_packets": [], "conflicts": len(conflicts)}
    for verifier, items in to_verify.items():
        (out / f"verify_items_{verifier}.json").write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        size = args.items_per_packet
        for number, start in enumerate(range(0, len(items), size), 1):
            packet_id = f"verify_{verifier}_{number:02d}"
            batch = items[start : start + size]
            (out / f"{packet_id}.md").write_text(render_verification_packet(packet_id, verifier, batch, guidelines), encoding="utf-8")
            manifest["verification_packets"].append({"packet_id": packet_id, "verifier": verifier, "items": len(batch)})

    fields = ["conflict_id", "packet_id", "paragraph_id", "sentence_id", "sentence", "entity_a", "entity_b",
              "option_C_claude", "option_G_gpt", "decision", "custom_relation", "note"]
    with (out / "human_conflicts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(conflicts)
    (out / "human_conflicts.json").write_text(json.dumps(conflicts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "adjudication_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
