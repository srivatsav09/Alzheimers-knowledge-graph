# Alzheimer's relation annotation guidelines (v1)

Schema: `relation_schema.json` (`alzheimers-relations-v1`).

## Task

For each sentence, list **every** relation the sentence itself states between two of
its listed entities. Any pair you do not list is treated as **no relation**. Annotation
is therefore exhaustive: missing a relation is an error, just like adding a wrong one.

## Rules

1. **Use only the listed entity IDs.** Do not invent, rename, or re-span entities. If a
   relation needs an entity that is not listed, skip it and mention it in `missing_entity_notes`.
2. **Same sentence only.** Do not use other sentences, background knowledge, or what you
   believe is true. Annotate what the sentence states, even if you think it is wrong.
3. **Direction matters.** `subject` is the source (cause, drug, test, gene); `object` is the
   target. For the symmetric predicates `interacts_with` and `associated_with`, order the
   pair by entity ID (lower ID as subject).
4. **Use the most specific predicate that fits.** `associated_with` is a fallback for
   correlations with no causal, risk, or directional wording.
5. **Respect the allowed types.** Each predicate lists allowed subject and object types.
   If no predicate fits the types, there is no relation for that pair.
6. **Nested entities.** When one listed entity contains another (for example "APOE ε4"
   and "APOE"), attach the relation to the span the sentence is actually about. Usually
   that is the longer, more specific span. Never relate an entity to an entity nested inside it.
7. **Abbreviations.** "Alzheimer's disease (AD)" gives two mentions of one concept. Do not
   relate them to each other. Annotate a relation once, using whichever mention is the
   grammatical argument.
8. **Lists and coordination.** "Aβ and tau cause neurodegeneration" gives two relations:
   (Aβ, causes, neurodegeneration) and (tau, causes, neurodegeneration).
9. **Polarity.** Use `negative` only when the sentence explicitly denies the relation
   ("was not associated with", "did not reduce", "failed to improve").
10. **Certainty.**
    - `asserted`: stated as a finding or fact.
    - `hedged`: stated with may, might, could, suggest, likely, potential, appear.
    - `hypothesized`: aims, hypotheses, questions, or trials with no outcome stated.
11. **Evidence.** Copy the shortest exact phrase from the sentence that expresses the
    relation (for example "most common cause of", "reduced", "was associated with").
12. **Methods, citations, statistics, and study descriptions** ("we recruited 200 patients
    with AD") usually express no biomedical relation. Leave them out unless a relation is
    actually claimed.

## Output format

Return only JSON:

```json
{
  "packet_id": "...",
  "reviewer": "claude | gpt",
  "relations": [
    {
      "paragraph_id": "...",
      "sentence_id": "S2",
      "subject": "E3",
      "predicate": "increases_risk_of",
      "object": "E7",
      "polarity": "positive",
      "certainty": "asserted",
      "evidence": "higher risk of",
      "note": ""
    }
  ],
  "missing_entity_notes": []
}
```

Sentences with no relations need no entry.

## Status of these labels

These are non-expert silver relation labels: two independent LLM reviews followed by
policy adjudication. They are evaluation data, not biomedical-expert gold.
