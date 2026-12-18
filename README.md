# Two-scale self-similarity

Code for finding the inner and outer self-similar ranges of a family of profiles, and their scaling exponents.
The methods are tested on synthetic data with a known ground truth and applied to turbulent channel flow.

> Paper: *Zhu, Bempedelis, & Steiros, 2026, Data-driven identification of multiscale self-similarity and asymptotic matching, Journal of Fluid Mechanics (under revision)*

## Layout

```
synthetic_case/       synthetic data, search scripts, post-processing/
turbulent_channel/    channel DNS data (dns-data/), search scripts, post-processing/
```

Run scripts save results to `*/results/`; post-processing scripts write figures to `figures/`.
Each script's docstring describes its inputs and outputs.


## Data

Channel DNS profiles from Lee & Moser (2015), Lozano-Durán & Jiménez (2014); please cite the original publications if you use them.
