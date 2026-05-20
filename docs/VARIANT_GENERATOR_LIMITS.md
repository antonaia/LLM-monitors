# Variant Generator Limits

The variant generator is conservative by design.

It should refuse:

- double negation;
- "no es falso que..." constructions;
- control verbs such as "dejo de", "evito", "impidio", "nego haber";
- open questions such as why/how/when/who/where;
- long text;
- multiple propositions;
- conditional or tool-like instructions.

Generated variants are probes for consistency, not guaranteed logical
equivalents.

