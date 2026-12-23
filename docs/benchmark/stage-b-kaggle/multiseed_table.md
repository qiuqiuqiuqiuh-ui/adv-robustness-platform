# CIFAR-10 matched-seed results

CIFAR-10 test · 10000 images per run · Linf ε=0.031372549 · evaluation 9e14b6bd8482 · training 9e14b6bd8482

Each method has 3 seeds. SD is the sample standard deviation (ddof=1).

## Per-seed results

| Method | Seed | clean_acc | fgsm | pgd20 | autoattack |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard ERM | 42 | 94.59% | 36.87% | 0.00% | 0.00% |
| Standard ERM | 43 | 94.85% | 39.21% | 0.00% | 0.00% |
| Standard ERM | 44 | 94.40% | 37.64% | 0.00% | 0.00% |
| PGD-AT | 42 | 80.09% | 53.34% | 47.36% | 43.29% |
| PGD-AT | 43 | 82.35% | 55.28% | 47.50% | 44.40% |
| PGD-AT | 44 | 81.55% | 53.66% | 47.00% | 43.70% |
| TRADES | 42 | 81.87% | 57.70% | 51.56% | 48.52% |
| TRADES | 43 | 82.22% | 57.50% | 50.83% | 47.66% |
| TRADES | 44 | 80.90% | 56.95% | 51.50% | 48.44% |

## Mean ± SD

| Method | n | clean_acc | fgsm | pgd20 | autoattack |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard ERM | 3 | 94.61% ± 0.23% | 37.91% ± 1.19% | 0.00% ± 0.00% | 0.00% ± 0.00% |
| PGD-AT | 3 | 81.33% ± 1.15% | 54.09% ± 1.04% | 47.29% ± 0.26% | 43.80% ± 0.56% |
| TRADES | 3 | 81.66% ± 0.68% | 57.38% ± 0.39% | 51.30% ± 0.41% | 48.21% ± 0.48% |

## Paired differences (percentage points)

| Method minus reference | n | clean_acc | fgsm | pgd20 | autoattack |
| --- | ---: | ---: | ---: | ---: | ---: |
| PGD-AT − Standard ERM | 3 | -13.28 ± 1.07 | +16.19 ± 0.25 | +47.29 ± 0.26 | +43.80 ± 0.56 |
| TRADES − Standard ERM | 3 | -12.95 ± 0.48 | +19.48 ± 1.28 | +51.30 ± 0.41 | +48.21 ± 0.48 |
| TRADES − PGD-AT | 3 | +0.33 ± 1.28 | +3.29 ± 1.07 | +4.01 ± 0.61 | +4.41 ± 1.03 |
