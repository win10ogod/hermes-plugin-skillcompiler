---
name: skillcompiler
description: Compile repeatable procedures into validated local programs and agent decisions, then review outcomes.
---

Use `skill_bank` to find an existing skill and `skill_run` with `load_only=true` to inspect its inputs and effects. Compile a named Hermes skill or supply Markdown as `content` to `skill_compile`. Keep judgment and unavailable tools agent-guided. Provide independent examples before programming and never include credentials in inputs or fixtures.

Run with `skill_run(name, action="run", input=..., run_id=...)`. Keep the same run ID for transport retries. On `needs_agent`, inspect the arguments, guidance, expected type and checks. Use only permitted tools. Return the actual JSON value with `action="resume"`, the same name and checkpoint, and `input`. To select a tied implementation, send a listed `asset_id` instead. If `effect_outcome` is `unknown`, verify the actual effect before resuming. Never repeat the action on a guess. A completed workflow still needs a task-level outcome check.

For a local failure use `action="repair"`, `trace_id`, `step` and observed `feedback`. For adoption, revision or retirement use `skill_propose` with a purpose and real evidence IDs from `skill_bank` view `evidence`. Inspect view `ledger` for the verdict. After a version change start a new run only when safe.

Interactive commands use `/skillc list`, `/skillc compile NAME`, `/skillc run NAME JSON`, `/skillc resume NAME CHECKPOINT JSON`, `/skillc bank` and `/skillc review`.
