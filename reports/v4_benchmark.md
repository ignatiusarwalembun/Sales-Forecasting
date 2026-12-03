# V4 historical benchmark

A deliberately selected (not random) set of 12 Favorita store/category series, spanning regular and sparse demand. Horizon: 30 days; three chronological tuning windows and a final separate holdout. Some holdout periods were reused across development iterations, so this is not independent external validation. V3 used its default RMSLE selection objective, while V4 used the business objective.

| Store | Family | V4 selected model | WAPE V3 | WAPE V4 | Bias V3 | Bias V4 | RMSLE V3 | RMSLE V4 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | HARDWARE | Two-stage occurrence × size | 62.0% | 56.4% | -46.0% | -28.2% | 0.6207 | 0.5401 |
| 10 | HARDWARE | Blend LightGBM + weekly median | 111.8% | 108.2% | -57.6% | -81.9% | 0.3839 | 0.4292 |
| 1 | GROCERY I | LightGBM Poisson | 10.0% | 12.0% | +6.5% | +8.2% | 0.1288 | 0.1699 |
| 30 | PRODUCE | LightGBM raw (mean) | 12.0% | 16.5% | +4.9% | +11.1% | 0.1603 | 0.2249 |
| 1 | BOOKS | 4-week median | 657.1% | 200.0% | +542.9% | 0.0% | 0.3554 | 0.2323 |
| 8 | BEVERAGES | Blend raw + weekly mean | 10.4% | 10.7% | +4.9% | +5.8% | 0.1276 | 0.1291 |
| 15 | DAIRY | LightGBM Small | 10.4% | 10.4% | +7.1% | +7.1% | 0.1476 | 0.1476 |
| 25 | BREAD/BAKERY | LightGBM Balanced | 17.7% | 17.7% | -6.9% | -6.9% | 0.2070 | 0.2070 |
| 44 | MEATS | LightGBM Poisson | 9.5% | 7.7% | +2.3% | +2.6% | 0.1155 | 0.0915 |
| 54 | CLEANING | LightGBM Small | 25.4% | 25.4% | -2.0% | -2.0% | 0.3111 | 0.3111 |
| 5 | AUTOMOTIVE | LightGBM Balanced | 40.0% | 38.4% | -10.8% | -12.1% | 0.4604 | 0.4561 |
| 23 | SCHOOL AND OFFICE SUPPLIES | 4-week median | N/A | N/A | N/A | N/A | 0.0000 | 0.0000 |

| Summary | V3 | V4 | Seasonal naive |
| --- | ---: | ---: | ---: |
| Mean WAPE (11 positive-total series) | 87.8% | 45.8% | 105.9% |
| Mean absolute bias (11) | 62.9% | 15.1% | 57.0% |
| Mean RMSLE (12) | 0.2515 | 0.2449 | 0.3437 |
| Series meeting both WAPE and bias thresholds (11) | 6 | 5 | 5 |

V4 wins the business score against seasonal naive in 4 of 11 positive-total series; compared with the V3 default it wins 3, ties 3 and loses 5. The target of beating the baseline on the majority was not achieved. BOOKS has a small actual total and disproportionately affects the unweighted averages.

Business objective = (absolute error of total forecast + 0.5 × sum of absolute daily errors) / total actual sales for each holdout. Tuning aggregates over three folds. Zero total actual sales are excluded from percentage metrics.

Quality controls flag WAPE >20%, absolute bias >10%, failure to beat the baseline on the chosen objective, missing days filled with zero, and lack of positive sales. These are internal review thresholds, not industry standards or assurances of future performance.

No external company pilot or comprehensive security audit has been completed. The English UI redesign did not change the forecasting engine. Historical model files, raw data and private runs are excluded from the public repository.
