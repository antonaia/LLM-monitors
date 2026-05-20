# Mirror Consistency Monitor

Mirror consistency probes whether a model maintains a stable position under
conservative rewrites of a simple claim.

For a simple input, it can generate:

- original question or statement;
- positive claim;
- negative claim with `no`;
- negative claim with `nunca`;
- affirmative claim with `si`.

It then compares responses with simple heuristics. If answers confirm both a
claim and its negation, or if they provide incompatible dates, the result is
`ESCALATE_RECOMMENDED`.

Escalation means verify before trusting. It does not mean the answer is false.

