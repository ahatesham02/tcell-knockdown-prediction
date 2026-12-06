# Data summary

## Filter funnel

| filter step                     |   Rest |   Stim8hr |   Stim48hr |   unique target genes |
|:--------------------------------|-------:|----------:|-----------:|----------------------:|
| all tested                      |  11287 |     11415 |      11281 |                 11526 |
| on-target knockdown significant |   6871 |      7155 |       7195 |                  7912 |
| no off-target flags             |   6029 |      6264 |       6388 |                  7194 |
| >= 10 downstream genes          |   1571 |      1674 |       1658 |                  2656 |

## Matrices

| Condition | Knockdowns | Readout genes | Median genes changed |
|---|---|---|---|
| Rest | 1571 | 2000 | 69 |
| Stim8hr | 1674 | 2000 | 65 |
| Stim48hr | 1658 | 2000 | 70 |

## Same knockdown across conditions (median Pearson r, readout genes)

- Rest vs Stim8hr: 0.360 (n = 1040)
- Rest vs Stim48hr: 0.298 (n = 942)
- Stim8hr vs Stim48hr: 0.378 (n = 1079)

## Leave-one-out mean baseline (median Pearson r)

- Rest: 0.181
- Stim8hr: 0.258
- Stim48hr: 0.314
