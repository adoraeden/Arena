# ARENA Experimental Framework

This is the intended experimental practice, not a claim that every supporting tool or automation already exists.

## 1. Experiment lifecycle
1. **Question:** State what the experiment is intended to answer.
2. **Hypothesis:** State an expected relationship or outcome that can be examined.
3. **Design:** Identify variables, controls, baselines, metrics, and evaluation conditions.
4. **Baseline:** Establish reference behaviour.
5. **Execution:** Run the documented configuration with explicit seeds.
6. **Analysis:** Summarise results and variability.
7. **Interpretation:** Separate observations from explanations and hypotheses.
8. **Limitations:** Record what the experiment does not establish.
9. **Follow-up:** Identify the next question or engineering requirement.

## 2. Reference environment contract
Before broad policy comparisons, document and verify against code/tests:
- world dimensions and boundary behaviour;
- perception features and normalisation;
- available actions and action masking;
- movement and action execution;
- resource placement, collection, regeneration, depletion;
- energy, death, lifespan, reproduction where relevant;
- episode initialisation, reset, termination, and step semantics;
- random number generation and seed propagation;
- learning reward and evolutionary fitness definitions;
- metrics and units.

Do not infer a rule from a variable name or visual effect alone.

## 3. Experimental configuration
As appropriate, record experiment identifier/version, environment parameters, policy/algorithm version, agent/resource counts, observation/action definitions, training parameters/budget, evaluation parameters/duration, seeds, reward/metric definitions, checkpoint references, and output paths.

The repository currently has a `configs/` placeholder, not a complete standard configuration system. Add configuration files when experiments demonstrate a need for reusable structured configuration. Avoid competing formats.

## 4. Randomness and repeated runs
- Record every seed and explain how environment, scenario, policy, and learner randomness are seeded.
- Use independent seeds where appropriate.
- Match scenario seeds across policies when valid for the design.
- Report seed and episode counts.
- Do not treat many episodes from a small number of seeds as equivalent to many independent seeds.
- State the unit used for means and standard deviations (episode-level or seed-level means).

## 5. Training/evaluation separation
- Identify training and validation/tuning episodes or data.
- Identify held-out evaluation conditions.
- Freeze policy parameters during evaluation unless online learning/adaptation is explicitly tested.
- Record checkpoint provenance and loading behaviour.
- Do not describe training reward trends as held-out performance.

## 6. Metrics
Select metrics to answer the question. Candidates include total/per-agent resources collected, survival rate/time, energy remaining/efficiency, reward, episode length, completion/termination rates, action distribution, variability across seeds, and computational cost where measured.

Define each metric, unit, aggregation level, and whether higher or lower is preferable. Fitness is not a universal proxy for intelligence.

## 7. Outputs and provenance
A mature record connects:

**Research question → design → configuration → code revision → seeds → checkpoint → raw outputs → analysis → finding and limitations.**

Preserve raw data needed to reproduce analysis where feasible. Summaries and plots do not replace raw data.

The current `.gitignore` excludes generated files under `results/` and model weights under `checkpoints/`, except `.gitkeep`. Locally generated outputs are therefore not automatically versioned. Decide deliberately which small reports should be tracked and which larger artefacts should be archived elsewhere. Consider repository size and provenance before committing generated data or model files.

## 8. Analysis and reporting
Each report should include question/hypothesis, method/conditions, baselines and fairness, seeds/episode counts/aggregation unit, metrics/results, observations, interpretation and alternatives, limitations, and reproduction instructions with code/checkpoint references.

Plots clarify data; they do not replace numerical reporting. Include variability where relevant.

## 9. Current gaps
The repository has experiment modules and runner scripts; a `configs/` placeholder; a `checkpoints/` placeholder with model files ignored; a few tracked historical reports/plots in `results/` while generated outputs are ignored; and an M86 runner that writes per-seed and aggregate JSON locally.

Intended improvements, not completed capabilities:
- standard configuration conventions;
- consistent metadata/provenance;
- a stable reference environment specification;
- clear training/validation/held-out evaluation;
- repeatable analysis from saved outputs;
- deliberate artefact versioning/archive policy.

Build only what the next credible experiment needs.
