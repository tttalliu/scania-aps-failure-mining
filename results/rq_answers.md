1. RQ1: Validation AP for the winner is 0.8643, versus 0.0167 for the dummy. Official test AP is 0.8927.
2. RQ2: Consult Member A's weighted/unweighted and SMOTE ablations; insert measured validation differences before submission.
3. RQ3: Consult Member A's raw/engineered/selection/PCA ablations; insert measured differences before submission. Leading permutation feature: ay_008.
4. RQ4: Validation cost changes from 31230 at threshold 0.5 to 6010 at the selected threshold. Official test cost is 12350.

Limitations: anonymized predictors, unknown vehicle IDs/timestamps, severe class imbalance, no external validation; benchmark cost is not a verified monetary estimate.

Future work: obtain vehicle IDs and timestamps for grouped temporal validation; evaluate on independent fleets; examine calibration and alternative cost ratios; collaborate with domain experts on feature meanings.
