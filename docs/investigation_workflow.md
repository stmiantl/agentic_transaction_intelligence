# Investigation Workflow

Generated from `build_investigation_graph()` in `src/workflow/graph.py`.

```mermaid
graph TD;
	__start__([__start__]):::first
	gather_evidence(gather_evidence)
	investigate(investigate)
	review(review)
	revise(revise)
	finalize(finalize)
	finalize_with_warnings(finalize_with_warnings)
	__end__([__end__]):::last
	__start__ --> gather_evidence;
	gather_evidence -.-> finalize_with_warnings;
	gather_evidence -.-> investigate;
	investigate --> review;
	review -.-> finalize;
	review -.-> finalize_with_warnings;
	review -.-> revise;
	revise --> review;
	finalize --> __end__;
	finalize_with_warnings --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Solid lines are unconditional edges. Dashed lines are conditional, decided at runtime by routing functions in `src/workflow/routing.py`:

| Decision Point | Condition | Target |
|---|---|---|
| `after_gather` | Evidence collected | `investigate` |
| `after_gather` | Both tools failed | `finalize_with_warnings` |
| `after_review` | Reviewer approved | `finalize` |
| `after_review` | Revision needed, budget remains | `revise` |
| `after_review` | Max revisions reached | `finalize_with_warnings` |

The `revise -> review` loop runs at most `max_revisions` times (default 1).
