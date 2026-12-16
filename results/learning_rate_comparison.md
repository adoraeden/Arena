# Learning Rate Comparison

## Experimental configuration

- Network architecture: 2-16-1
- Training examples: 100
- Evaluation examples: 25
- Epochs: 100
- Random seed: 42
- Learning rates: 0.01, 0.05, 0.1, 0.2

## Results

| Learning rate | Initial training loss | Final training loss | Initial evaluation loss | Final evaluation loss |
|---:|---:|---:|---:|---:|
| 0.01 | 0.534271 | 0.000040 | 0.632184 | 0.000080 |
| 0.05 | 0.534271 | 0.000026 | 0.632184 | 0.000036 |
| 0.1 | 0.534271 | 0.000031 | 0.632184 | 0.000037 |
| 0.2 | 0.534271 | 0.000234 | 0.632184 | 0.000291 |

## Observations

- The lowest final evaluation loss in this run was 0.000036, using learning rate 0.05.
- All experiments used the same random seed, dataset sizes, network architecture, and epoch count.
- These results describe one controlled run; they do not establish a universally optimal learning rate.
