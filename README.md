# AquaCrop Irrigation Decision Research

A research scaffold for studying whether a tool-using language model can make useful irrigation decisions at a justifiable cost. AquaCrop-OSPy simulates crop and soil responses. A conventional Management Allowed Depletion (MAD) controller is the baseline. The LLM training data uses pairwise action preferences from AquaCrop counterfactual rollouts; it does not imitate the old threshold controller.

## Current research design

At a decision state, test feasible first-day irrigation amounts under AquaCrop. After each candidate action, continue the season with the same MAD controller and compare final dry yield. The preferred action is the one with the best simulated yield under the shared water budget; lower seasonal irrigation breaks exact yield ties. Repeating this at states encountered under MAD produces prompt/chosen/rejected examples for Direct Preference Optimization (DPO).

The MAD rule triggers when root-zone depletion reaches a specified fraction of total available water (TAW), then applies water to refill the depletion, within daily and seasonal limits. The current default is 50% MAD. This is a study setting, not a universally optimal agronomic threshold; justify or calibrate it for the crop and soil used.

## Important limitation of the generated labels

The current offline teacher scores actions using the **realized weather for the rest of that historical season**. That is perfect future knowledge. It is an oracle-style counterfactual benchmark, not an operational forecast, and the LLM prompts omit future realized weather. A model trained on one season cannot reliably learn a general weather-to-irrigation policy from these labels. The generated files are a pipeline demonstration. For defensible training, collect many independent years/locations and replace oracle future weather with archived forecasts or a documented ensemble of plausible future weather scenarios. Keep test years out of training and tuning.

## Generate preference data

From this directory, after installing AquaCrop dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-aquacrop.txt
.venv/bin/python -m scripts.generate_historical \
  --latitude 40.11 --longitude -88.24 \
  --years 2026 --planting 05-01 --end 10-01 \
  --water-budget-mm 200 --mad-fraction 0.5 \
  --output data/irrigation-preferences-2026
```

The example location is near Urbana, Illinois. Weather comes from Open-Meteo's ERA5 archive: gridded reanalysis, not a particular station's observations. The crop is maize; soil uses AquaCrop's SandyLoam preset; initial moisture is 70% by assumption. All irrigation comparisons within a season share those inputs. Generated files are ignored by Git.

For each year, the output includes:

- `inputs/weather.csv`, `source.json`, and `provenance.json`: input series, raw API response, and source/coordinate/unit metadata.
- `teacher/preferences.jsonl`: DPO records with `prompt`, `chosen`, and `rejected` fields. Each record compares the best action from the candidate set with one alternative at a MAD-visited state.
- `teacher/planner_traces.jsonl`: full candidate yields and irrigation totals used to make those preferences.
- `teacher/mad_reference.csv`: season outcome for the MAD controller.
- `teacher/manifest.json`: thresholds, budgets, counts, and methodological limitations.
- Top-level `training_preferences.jsonl` and `dataset_manifest.json`: aggregated training records and provenance summary.

The action set is 0, then 5 mm increments through the daily irrigation limit, including the limit itself. The default seasonal water budget is 200 mm. These are experimental settings and must be justified for the chosen scenario. Every candidate is evaluated from the same preceding MAD action sequence, then the same MAD continuation rule. Thus comparisons are paired within the simulator, but labels inherit that continuation policy and weather-model assumptions.

## Fine-tuning plan

`training_preferences.jsonl` is a preference dataset, not chat-style imitation data. On the separate GPU machine, use a compatible Hugging Face TRL DPO setup with LoRA/QLoRA: the prompt is the observed state, `chosen` is the preferred irrigation JSON, and `rejected` is an alternative action. Adapt the JSON action format to the selected model's chat template and validate that the loader preserves the prompt/chosen/rejected pairing. No model training runs in this repository yet.

A future agent runtime should give the LLM explicit tools, such as `evaluate_irrigation_candidates` and `apply_irrigation`. The model should decide whether to request candidate evaluations, inspect returned simulated yields, choose an amount, and replan after the next observation. This tool-using loop is not implemented yet; preference fine-tuning alone creates a learned decision policy and does not establish agentic behavior.

## Defensible evaluation

Compare at least MAD, a fixed AquaCrop optimizer/planner, and the LLM system on identical held-out weather years, crop/soil assumptions, initial water, and seasonal water budgets. Report final dry yield, irrigation use, constraint violations, AquaCrop calls, LLM inference cost/latency, and total cost per simulated season (and per hectare if costs can be grounded). Use a separate validation split for MAD/planner/model tuning. Compare the LLM's tool-using runtime with the same tools orchestrated by a fixed workflow; that isolates whether adaptive tool use earns its extra cost. Do not claim superiority from the single-year demonstration.

## Files

- `irrigation_sim/aquacrop_env.py`: AquaCrop adapter, daily observations/actions, root-zone water accounting, and seasonal water-budget enforcement.
- `irrigation_sim/planner.py`: MAD baseline and matched counterfactual rollout teacher.
- `scripts/generate_historical.py`: historical weather download and dataset orchestration.
- `scripts/generate_preferences.py`: counterfactual action scoring and DPO record export.
- `scripts/run_aquacrop.py`: standalone MAD reference run.
- `requirements-aquacrop.txt`: pinned AquaCrop-OSPy version.
- `irrigation_sim/soil.py`, `crop.py`, `weather.py`, `env.py`, and `scripts/run_episode.py`: legacy synthetic learning prototype; they are not used by the AquaCrop preference pipeline.

## Data and model references

- [FAO AquaCrop](https://www.fao.org/aquacrop)
- [AquaCrop-OSPy](https://github.com/aquacropos/aquacrop)
- [AquaCrop-OSPy optimization examples](https://aquacropos.github.io/aquacrop/notebooks/AquaCrop_OSPy_Notebook_3/)
- [FAO explanation of crop water depletion and MAD/RAW](https://www.fao.org/4/X0490E/x0490e0e.htm)
- [Open-Meteo historical weather documentation](https://open-meteo.com/en/docs/historical-weather-api)
