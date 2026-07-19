# TravelPlanner data for FormalFlow

The original TravelPlanner files are not redistributed. Obtain them from the
[official TravelPlanner GitHub repository](https://github.com/OSU-NLP-Group/TravelPlanner)
or its linked dataset release.

FormalFlow's converter needs these four files:

```text
dataset/TravelPlanner/source/
  train.csv
  train_ref_info.jsonl
  validation.csv
  validation_ref_info.jsonl
```

The CSV files contain queries and structured constraints. The matching JSONL
files contain candidate transportation, restaurant, attraction, and
accommodation resources.

Generate the unified input with:

```bash
PYTHONPATH=src python dataset/TravelPlanner/scripts/convert_travelplanner_to_unified.py \
  --data-dir dataset/TravelPlanner/source \
  --output dataset/TravelPlanner/requirements.json \
  --splits train validation
```

The tracked `requirements.json` is the converted input used by FormalFlow. Only
train and validation are converted because the public test split does not expose
all structured hard constraints required by this conversion.

The upstream database and evaluator can also be placed below `source/` when
needed for official TravelPlanner tooling, but neither is required by the
converter and the complete directory remains ignored by Git.
