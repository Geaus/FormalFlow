# Runner

Runtime orchestration code will live here:

- loading unified requirements;
- asking the LLM to produce a formal planning IR;
- invoking the SMT solver to construct the actual plan;
- checking the solver result and applying repair feedback when needed;
- saving run logs, trajectories, and final outputs.

Experiment definitions and result summaries belong in the top-level
`experiments/` directory, not here.
