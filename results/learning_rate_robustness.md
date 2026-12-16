# Multi-Seed Learning-Rate Robustness

## Experimental configuration

- Network architecture: 2-16-1
- Trainable parameters: 65
- Training examples per seed: 100
- Evaluation examples per seed: 25
- Epochs: 100
- Random seeds: 42, 123, 7, 99, 2026
- Learning rates: 0.01, 0.05, 0.1, 0.2
- Total experiments: 20
- Standard deviation: sample standard deviation (ddof=1)

## Aggregate results

| Learning rate | Mean training loss | Training loss SD | Mean evaluation loss | Evaluation loss SD |
|---:|---:|---:|---:|---:|
| 0.01 | 0.000224 | 0.000227 | 0.000223 | 0.000228 |
| 0.05 | 0.000064 | 0.000055 | 0.000090 | 0.000085 |
| 0.1 | 0.000049 | 0.000036 | 0.000079 | 0.000071 |
| 0.2 | 0.000110 | 0.000110 | 0.000128 | 0.000122 |

## Individual experiment results

| Seed | Learning rate | Final training loss | Final evaluation loss |
|---:|---:|---:|---:|
| 42 | 0.01 | 0.000040 | 0.000080 |
| 42 | 0.05 | 0.000026 | 0.000036 |
| 42 | 0.1 | 0.000031 | 0.000037 |
| 42 | 0.2 | 0.000234 | 0.000291 |
| 123 | 0.01 | 0.000567 | 0.000550 |
| 123 | 0.05 | 0.000144 | 0.000209 |
| 123 | 0.1 | 0.000066 | 0.000132 |
| 123 | 0.2 | 0.000226 | 0.000220 |
| 7 | 0.01 | 0.000112 | 0.000074 |
| 7 | 0.05 | 0.000031 | 0.000041 |
| 7 | 0.1 | 0.000037 | 0.000040 |
| 7 | 0.2 | 0.000027 | 0.000033 |
| 99 | 0.01 | 0.000055 | 0.000037 |
| 99 | 0.05 | 0.000019 | 0.000014 |
| 99 | 0.1 | 0.000009 | 0.000009 |
| 99 | 0.2 | 0.000020 | 0.000013 |
| 2026 | 0.01 | 0.000343 | 0.000377 |
| 2026 | 0.05 | 0.000098 | 0.000150 |
| 2026 | 0.1 | 0.000101 | 0.000175 |
| 2026 | 0.2 | 0.000041 | 0.000085 |

## Observations

- Lowest mean evaluation loss: 0.000079 at learning rate 0.1.
- A lower evaluation-loss standard deviation indicates less variation across the tested seeds.
- Results describe five selected seeds and do not establish universal learning-rate performance.
