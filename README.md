# Navapur ETA V9

**AI Confluence 2026 · IIT Guwahati**

The model predicts the number of minutes from order placement to delivery. A short trip can take much longer when the pickup and drop lie on opposite sides of a pattern we inferred from the data. We estimate the likely detour, then account for pickup demand, rider profiles and local variation in travel times.

V9 recorded a lower root mean squared error (RMSE) than V8 on **all seven local splits**. Mean RMSE changed from **4.6627 to 4.6552 minutes**. These splits overlap, and the difference is small. The private score remains unknown.

![Delivery times by distance and the seven matching validation results](evidence/Validation.png)

## Reproduce the submission

Use the official dataset.zip and Python 3.12 in a fresh environment. The notebook contains the training code. In Colab, use a CPU runtime, keep VERSION set to V9, run every cell and upload dataset.zip when prompted. For a local run, put dataset.zip in this directory and execute the following commands.

```sh
python -m pip install -r requirements.txt
python run.py --data dataset.zip
python verify.py --data dataset.zip --file outputs/Navapur_V9.csv
```

The runner can also read an extracted directory containing train.csv, test.csv and sample_submission.csv. The separate verifier expects the ZIP. It checks the header, size, numeric values and every ID against the official template and test file. It reports the SHA-256 digest for comparison with evidence/submission_sha256.txt. Use the original row order and the pinned dependencies. Floating-point arithmetic can differ across machines.

The following commands are optional. Use the first for the seven validation scores and a final fit. The second reproduces the V8 comparison, error breakdowns and calibration experiment. The third runs a separate comparison of route features. The last two commands regenerate the chart from the evidence directory. The plotting dependency is optional.

```sh
python run.py --data dataset.zip --validate
python diagnostics.py --data dataset.zip --out evidence
python routes.py --data dataset.zip --out evidence
python -m pip install matplotlib
python plot.py
```

To reproduce an earlier entry, run one of the following commands. Each writes its own versioned CSV. The notebook accepts VERSION set to 'V8', 'V7', 'V6' or 'V5' as well.

```sh
python run.py --data dataset.zip --v8
python run.py --data dataset.zip --v7
python run.py --data dataset.zip --v6
python run.py --data dataset.zip --v5
```

## Why estimate a detour?

For one set of 15,477 held-out orders (seed 42), we compared deliveries with a direct distance greater than 1 km and at most 2 km. The opposite-side group took 17.58 minutes longer on average.

| Group | Orders | Mean direct distance | Mean estimated route | Mean delivery time |
|---|---:|---:|---:|---:|
| Same side | 3,129 | 1.48 km | 1.48 km | 30.06 min |
| Opposite sides | 267 | 1.62 km | 4.80 km | 47.64 min |

The groups can differ in other ways. We therefore fit two simpler gradient boosting models with identical settings. Both use order, location, rider and previous pickup information, including direct distance. The second adds only a crossing indicator and an estimated two-leg route length. The table shows means across all seven splits.

| Orders | Original features, RMSE in minutes | With route features, RMSE in minutes |
|---|---:|---:|
| All | 7.926 | 6.845 |
| Opposite sides | 13.333 | 9.916 |

This experiment tests the predictive value of the route features. Both V8 and V9 already include them. We have no observed road network or trip traces. The fitted boundary and three possible crossings describe patterns in fictional records. We cannot identify a physical obstacle or show that a detour caused a particular delay.

## The V8 foundation

1. **Clean the partner records.** Convert UTC timestamps marked Z to IST. Treat the other two formats as local time. Standardize vehicle names and payment labels. Group nearby pickup locations within cuisine using DBSCAN with a 0.0003-degree neighborhood. Use a 0.0002-degree neighborhood for drops. Missing age gets a separate category. Source format, age, rating and vehicle define a rider profile that may represent multiple people.
2. **Estimate the route.** Fit a regularized additive model on five training folds. Use spatial patterns in the resulting errors to adjust a smooth boundary with 53 knots. We chose its initial shape and three crossing candidates through exploratory analysis of the labeled data. For endpoints on different sides, take the shortest two-leg path through a candidate. Otherwise use direct distance.
3. **Separate delay and travel.** Alternate regularized least-squares updates for a fixed delay plus route length multiplied by pace, date and time factors. These fitted components have no separately observed labels. A preliminary six-pass fit flags dates with an average date factor above 1.18. Internal names such as weather and wet refer only to these inferred date effects.
4. **Estimate workload.** Count orders and items strictly before the current timestamp. Exclude ties. Estimate previous-trip duration and the possible return to a pickup using a preliminary model. We never read another order’s actual duration as its lagged trip time.
5. **Learn residual corrections.** Five-fold predictions within each training split provide residuals for the tree and neural models. A second fit uses 29 updates, stronger shrinkage on sparse routes and less weight on long, variable trips. Its neural component scales the errors using estimated service time, travel time and profile variability.
6. **Calibrate locally.** For each prediction, find up to 64 similar training orders in each of three neighborhoods within the same rider profile. These compare pickup location with clock time, pickup location with calendar date, and pickup location alone. Gaussian weights emphasize closer cases. Six additional zero-error observations weaken the adjustment where evidence is scarce. As profile variability rises from 3.8 to 4.8 minutes, the model shifts emphasis from time of day to calendar date. The correction uses only out-of-fold training residuals.

| Forecast | Base weight | Implementation |
|---|---:|---|
| Meal and route effects | 13% | effects.py, adaptive.py |
| Day and shift effects | 10.5% | temporal.py, variant 1 |
| Earlier demand and profile reliability | 13% | temporal.py, variant 2 |
| Pickup timing and traffic | 9% | dispatch.py |
| Four-network average | 12.5% | network.py |
| Stronger regularization for rare routes | 17% | temporal.py, variant 3 |
| Five-network average with uncertainty scaling | 25% | smooth.py |

We add the local adjustment in neighbors.py after averaging the seven forecasts. This reproduces the V7 estimate before clipping.

### Correct for profile variability

The file eta/calibration.py implements the following steps.

1. Let q equal the training profile spread minus 3.1, divided by 2.25 and clipped to the interval from 0 to 1. Values above 5.35 minutes receive the maximum uncertainty weight.
2. Clip the difference between the weighted average and the 29-pass structural estimate to ±10 minutes. Multiply it by 0.40 × (1 − q) − 0.065 × q. Add the result to the V7 estimate. This bounds the main adjustment to ±4 minutes.
3. Give the local correction up to 12% more weight for stable profiles. Subtract up to 58% of the rating-by-shift effect and apply a correction for the slow-day crossing effect. Both input effects are capped at ±1 minute before scaling. The slow-day correction multiplier ranges from 0.35 to 1.40. Keep the V8 estimate nonnegative.

These settings were selected on the two development splits. We retained the seven forecast weights from V7. Each neural network uses two hidden layers of 96 and 48 units. The seeds, models, weights and training settings are in the source.

## How V9 uses disagreement between estimates

V9 starts with the V8 estimate. When several fits disagree, the adjustment depends on the same profile variability measure q. Here q is zero for the most consistent profiles and one for the least consistent.

1. **Compare the delay and travel estimates.** Three fits differ in how they treat order history, sparse observations and uncertain trips. Clip the difference between each successive pair to ±3 minutes. As q increases from zero to one, the weight for the third minus the second falls from 0.29 to 0.035. The weight for the second minus the first rises from 0.13 to 0.19. The implementation is in eta/finalize.py.
2. **Rebalance the forecasts.** With more consistent profiles, shift a little weight toward the regularized tree. At higher variability, shift a little toward the first neural average. The adjustment is limited to ±1 minute.
3. **Estimate differences by area and shift.** An additional fit in eta/region.py estimates profile effects by pickup coordinates, area, side of the boundary, time of day and fortnight. It reduces the influence of some noisy effects. Take 14% to 22% of the difference between this fit and the third fit, capped at ±1.4 minutes. For example, a 3-minute difference adds 0.66 minutes at q = 0 and 0.42 minutes at q = 1.

The following comparison adds the steps in order. It cannot isolate the effect of changing the order or removing interactions.

| Cumulative model | Mean RMSE in minutes |
|---|---:|
| V8 | 4.6627 |
| Add the two differences between successive fits | 4.6587 |
| Rebalance the forecasts | 4.6573 |
| Add area and shift effects to obtain V9 | 4.6552 |

## What changed on held-out orders?

Each split fits on 61,905 orders and holds out 15,477. RMSE gives extra weight to large errors. Mean absolute error (MAE) weights each minute equally. The last two columns count orders with absolute errors greater than ten minutes.

| Seed | V8 RMSE | V9 RMSE | V9 MAE | V8 over 10 min | V9 over 10 min |
|---|---:|---:|---:|---:|---:|
| 42 | 4.6917 | 4.6835 | 3.2540 | 656 | 651 |
| 786 | 4.6230 | 4.6094 | 3.2047 | 579 | 584 |
| 2026 | 4.6051 | 4.6007 | 3.1742 | 591 | 585 |
| 19 | 4.7079 | 4.7008 | 3.2384 | 628 | 624 |
| 9157 | 4.7454 | 4.7363 | 3.2236 | 600 | 598 |
| 3141 | 4.5756 | 4.5709 | 3.1778 | 594 | 592 |
| 6872 | 4.6902 | 4.6845 | 3.2295 | 602 | 603 |

Mean RMSE fell by 0.16%. Mean absolute error changed from 3.223 to 3.215 minutes. The number of misses over ten minutes increased on two of the seven splits. Trips across the estimated boundary remain more difficult, with mean V9 RMSE of 6.65 minutes compared with 4.22 for trips on the same side.

We checked two potential weaknesses. On split 6872, opposite-side RMSE rose slightly from 6.631 to 6.639 minutes despite the overall gain. Across all seven comparisons, orders in higher-variability rider profiles accounted for 11.4% of validation observations and 56.2% of V9 misses larger than ten minutes. These percentages count an order each time it appears in a validation split. The profiles measure the model’s past error and cannot establish how an individual rides.

## How much can we infer?

- Seeds 42 and 786 guided the V9 adjustments. Seeds 2026, 19, 9157 and 3141 appeared in earlier experiments. On those six splits together, mean RMSE was 4.6581 for V8 and 4.6503 for V9. We fixed the settings before checking the additional split, seed 6872. It gave 4.6902 and 4.6845, respectively. Some orders in that split also appeared in prior experiments. We have no independent external test set with labels.
- We refit the boundary and model on each outer training partition. Inner folds share the outer boundary. Unlabeled coordinate clustering uses both official input files. Earlier activity can include unlabeled input rows. The learned group effects and neighbor correction use labeled training rows across the supplied period. This is a batch competition model. A live deployment would need a chronological evaluation.
- IDs serve only to restore submission order. We used no external datasets, manual test labels or cross-team inputs. AI assisted with development and analysis. The final fit uses 77,382 labeled rows for 33,061 predictions.


### Sensitivity to the mix of dates

On split 6872, V9 had lower total squared error on 70 of 120 dates. We resampled dates with replacement 5,000 times, keeping every order on each sampled date and comparing both models on the same draws. The middle 95% of the reductions in RMSE ranged from -0.0001 to 0.0113 minutes on this split. Across the seven splits, three ranges included zero. This check holds the fits fixed and only varies the dates represented. It cannot measure uncertainty from retraining or predict performance on a later month. Run diagnostics.py to regenerate evidence/date_sensitivity.csv.

## Evidence files

Open evidence/Explorer.html in a browser to examine each split and group offline. The explorer embeds a snapshot of the saved summaries. The validation table includes bias (prediction minus actual), the 90th percentile of absolute errors, and separate groups above and below a profile spread of 4.5 minutes. The comparison files are evidence/validation.csv, evidence/ablation.csv, evidence/route_test.csv and evidence/distance_bands.csv. The chart uses six intervals up to 9 km. All aggregate scores include longer trips.

See evidence/Reproduction.txt for the exact environment, input fingerprints and checks on the default notebook and Python runs.

The GitHub package excludes the competition dataset and prediction files. Use the organizers’ original archive to reproduce them.
