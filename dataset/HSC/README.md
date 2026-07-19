# HSC data for FormalFlow

The original HSC files are not redistributed. Download them from the
[official HSC GitHub repository](https://github.com/wangxiaohit/HSC) and place
the following files in the ignored `source/` directory:

```text
dataset/HSC/source/
  requirements.json
  workflow.json
  normalized_model.json
  best_solution.json
```

Their roles are:

- `requirements.json`: natural-language composition requirements;
- `workflow.json`: workflow structure and QoS constraints;
- `normalized_model.json`: service candidates and normalized QoS attributes;
- `best_solution.json`: reference service selections used as `gold_steps`.

Generate FormalFlow's unified input with:

```bash
PYTHONPATH=src python dataset/HSC/scripts/convert_to_unified.py \
  --base-dir dataset/HSC/source \
  --output dataset/HSC/requirements.json \
  --top-k 50
```

The converter retains samples with at least one non-zero hard constraint,
compacts each task's service candidate list, and preserves a reference selection
when available. Add `--filter-infeasible` to run a slower satisfiability filter.

The tracked `requirements.json` is the converted input used by FormalFlow.
`service_catalog.json` and `task_description.json` support global retrieval and
domain-specific evaluation. Generated embeddings and `requirements.full.json`
are local artifacts and are ignored.
