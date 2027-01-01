# Baseline Reproduction and Matched Policy Evaluation Protocol

**Status:** R1 protocol defined; the common evaluator, runner, and tests are implemented and CI-verified. Local checkpoint verification and execution remain outstanding.  
**Scope:** The existing single-agent resource-foraging reference environment and the currently supported rule-based, imitation, and tabular Q-learning policies.  
**Research question:** How do the currently available frozen decision policies differ in resource acquisition when evaluated on identical starting scenarios in ARENA's reference environment?

This is a bounded initial investigation. It is not a claim that one algorithm is generally superior, and it does not test multi-agent cooperation, long-term survival, or robustness to environmental change.

## 1. Why two evaluation tracks are needed

The historical M83 and M87 evaluations used different population sizes. M83 evaluated five agents in each episode; M87 evaluated one. Their reported resource-per-agent values must therefore remain separate.

The research sequence is:

1. **R2 — Reproduce historical baselines:** rerun M83 and M87 with their original configurations where the required checkpoints are available. The purpose is to verify the recorded results and preserve their original scope.
2. **R3 — Matched policy comparison:** evaluate the eligible frozen policies using one shared scenario bank and one common configuration. Only these new matched results may be compared directly.

Do not merge historical M83 and M87 averages into one ranking.

## 2. Historical baseline reproduction specifications

### M83 — Rule-based teacher versus Xavier imitation policy

Reproduce the checked-in M83 runner configuration:

| Setting | Value |
|---|---:|
| Scenario seeds | 42, 123, 7, 99, 2026 |
| Episodes per scenario seed | 10 |
| Total episodes per policy | 50 |
| Agents per episode | 5 |
| Initial resources per episode | 3 |
| Resource spawning | Default spawner enabled: 5-second interval, 2 resources per spawn, maximum 10 active resources |
| Episode duration | 10 seconds |
| Fixed timestep | 1/60 second |
| Policies | Rule-based teacher and fixed Xavier imitation checkpoint |

The M83 evaluator constructs Simulation without an explicit ResourceSpawner, so the engine creates its default spawner. The two policies receive independent copies of the same initial scenario and use the same episode seed, so their spawner configuration and seeded spawn process are matched within each episode. The imitation checkpoint is the 11–16–4 Xavier checkpoint used by M83. This differs from M87, which explicitly disables dynamic spawning.

### M87 — Frozen tabular Q-learning policies

Reproduce the checked-in M87 runner configuration:

| Setting | Value |
|---|---:|
| Training checkpoint seeds | 42, 123, 7, 99, 2026 |
| Evaluation scenario seed | 2027 |
| Episodes per checkpoint | 10 |
| Total episodes | 50 |
| Agents per episode | 1 |
| Resources per episode | 3 |
| Steps per episode | 600 |
| Fixed timestep | 1/60 second |
| Action selection | Greedy, deterministic tie-breaking |
| Learning and exploration during evaluation | Disabled |

Each of the five saved Q-tables receives the same ten generated starting scenarios. The Q-table and learner RNG must remain unchanged during evaluation.

These historical reproductions are separate baselines. Their differing agent counts are intentional because the aim is to reproduce the original experiments, not retrospectively make their numbers directly comparable.

## 3. R3 matched comparison: reference configuration

The following is the proposed common configuration for the first direct comparison:

| Setting | Selected value |
|---|---:|
| World | 1,000 × 700 world units |
| Agents per episode | 1 |
| Initial resources | 3 |
| Initial agent energy | 100 |
| Resource spawning | Disabled |
| Existing-resource regeneration | Current default, 2 units/second |
| Episode steps | 600 |
| Fixed timestep | 1/60 second |
| Episode duration | 10 simulated seconds |
| Evaluation mode | Frozen policy; no learning |

All policies must receive identical initial agent and resource states for a given scenario. Each policy must run in a fresh simulation created from a copy of that scenario; one policy's actions or resource collection must not affect another policy's run.

The one-agent scope is deliberate. It matches the existing Q-learning reference setup and avoids introducing multi-agent interactions into this first comparison. Consequently, AVOID_AGENT is not available in these episodes, and this study makes no claim about agent avoidance or multi-agent behaviour.

The ten-second horizon is retained to keep the first comparison close to M87. It is a short resource-acquisition test, not a meaningful test of energy depletion or lifespan pressure. An agent starting with 100 energy and consuming 1 energy unit/second can survive the full episode without collecting anything. Survival rate is therefore a secondary diagnostic, not evidence of long-term robustness.

## 4. Eligible policies

Include the following policy instances:

1. **Rule-based policy:** the existing RuleBasedPolicy, serving as the hand-designed reference baseline.
2. **Imitation policy:** the fixed Xavier 11–16–4 checkpoint used in M83. It is one trained checkpoint, not a sample of imitation-training seeds.
3. **Tabular Q-learning:** all five M87 checkpoints, one for each training seed (42, 123, 7, 99, 2026). Report each checkpoint separately; do not select only the strongest checkpoint.

The class-weighted imitation variant and evolutionary/neuroevolutionary controllers are not included in this first comparison. They can be added only after their checkpoint files, training provenance, action-selection path, and frozen-evaluation behaviour have been verified. A policy must not be silently retrained when its expected checkpoint is missing.

The five Q-learning checkpoints provide information about variation across Q-learning training seeds. The single Xavier imitation checkpoint does not provide an equivalent estimate of imitation-training-seed variation; that limitation must remain visible in the analysis.

## 5. Shared scenario bank

Use five separate scenario-generation seeds:

31027, 31028, 31029, 31030, 31031.

Generate ten episodes from each seed, giving **50 matched starting scenarios**. These seeds are reserved for the R3 comparison and are separate from the recorded M87 evaluation seed (2027) and the listed Q-learning training seeds.

Identify each scenario by its scenario seed and episode index. Generate the scenario bank once, then give every eligible policy an independent copy of every scenario. The agent's initial position and state, resource positions, resource quantities, and resource parameters must match exactly across policies for each scenario ID.

If a scenario cannot be reproduced exactly for all policies, exclude it from the paired comparison and record why. Do not replace a failed scenario silently.

The scenario generator must be the same for every policy. A seed by itself is not sufficient provenance: also record the generator implementation and code revision.

## 6. Evaluation boundaries

- Load each trained policy from its identified checkpoint before evaluation.
- Do not update network parameters or Q-values during evaluation.
- Disable epsilon exploration for Q-learning and use the existing deterministic greedy tie-break.
- Use the same action-execution and simulation rules for all policies.
- Create a fresh simulation and independent policy instance for each policy–scenario pair.
- Record the checkpoint identity and verify that learned parameters remain unchanged. For Q-learning, also verify that the learner RNG state is unchanged.
- Do not tune a policy after examining the R3 scenario-bank results and then report the tuned result as the same evaluation. Any tuning creates a new policy version and requires a separately identified evaluation.

## 7. Metrics and analysis

### Primary outcome

**Resources collected per agent per episode**, in resource units. With one agent per episode, this is the agent's total collected resource quantity.

### Secondary outcomes

- Survival time, in simulated seconds.
- Survival rate, as the fraction of episodes in which the agent remains alive at the end.
- Final energy, in energy units.
- Action counts and action proportions, to help explain behaviour.
- Total reward, reported as a diagnostic only.
- Q-learning state coverage, reported only for Q-learning checkpoints.

Reward must not be the primary performance measure. The current reward includes positive survival-time reward, so an agent can receive reward while collecting no resources. Reward and resource collection answer different questions.

For every policy or checkpoint, report episode-level results and summary statistics across the same 50 scenario IDs. Report mean, standard deviation, median, and range for the primary outcome. Also report the five scenario-seed group summaries so that results are not hidden behind one aggregate.

For matched policy comparisons, calculate per-scenario differences in resources collected against the rule-based reference. Preserve the paired episode records so the comparison can be independently checked.

For Q-learning, report:
- the 50-episode summary for each training checkpoint;
- the mean and sample standard deviation across the five checkpoint-level means.

Do not treat the 250 Q-learning checkpoint–scenario runs as 250 independent training seeds. The checkpoint and scenario sources of variation are distinct. For the single imitation checkpoint, report scenario variation only; do not imply that it measures variation across imitation-training seeds.

## 8. Reproducibility and artifact provenance

Every run must record:

- Git commit SHA and whether the working tree had uncommitted changes;
- Python version and dependency environment;
- experiment and runner name;
- policy type and policy/checkpoint identifier;
- checkpoint training seed, where applicable;
- checkpoint file path and SHA-256 hash;
- scenario-generation seeds, episode indices, and scenario-generator revision;
- complete environment and evaluation configuration;
- action-selection mode and whether learning/exploration were disabled;
- per-episode raw metrics and aggregate summaries;
- integrity checks showing that the evaluated policy was not modified.

Expected local output location for the matched comparison:

**results/policy_evaluation/r1_matched_reference/**

Keep one raw record per policy–scenario pair and a separate aggregate report. Generated result files and checkpoints are currently local artifacts rather than guaranteed Git-tracked files. Preserve them and record their hashes; do not assume that a path in a script proves the checkpoint is present. Missing or unverifiable checkpoints block that policy's run.

After results are reviewed, record only verified summaries and limitations in the experiment register. Do not replace raw output with a manually copied aggregate.

## 9. Scope of later robustness work

The reference comparison above holds the environment fixed. It does not establish robustness or generalisation.

A later controlled-variation study should change one environmental factor at a time, preserve a reference condition, and use scenario seeds not used for policy training or tuning. Candidate factors include resource count/density and resource spatial distribution. Select the factor and its levels only after the reference comparison is reproducible. Multi-agent population changes and longer survival horizons should be treated as separate experimental questions, not mixed into the first variation.

## 10. R1 completion checklist

R1 is complete only when:

1. The environment contract and this protocol are reviewed and internally consistent.
2. The eligible local policy checkpoints are present, load successfully, and have recorded identities and hashes.
3. The common evaluator can load the eligible policies and construct the same scenario bank for each policy.
4. CI tests verify deterministic scenario generation, matched scenario fingerprints, independent scenario handling, frozen-policy integrity, and checkpoint validation.
5. A local execution produces the expected raw policy–scenario records and aggregate report, and the output is reviewed for completeness.

The evaluator implementation and CI checks are complete. Local checkpoint verification and report generation remain outstanding, so R1 remains **in progress**. R2 historical baseline reproduction and R3 matched comparison must not be described as completed before their respective runs and outputs have been verified.
