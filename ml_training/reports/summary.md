# Model comparison (leave-one-cell-out)

## rul_cambridge  (10 cells, 1331 spectra)

| Feature set | Best model | MAE (cycles) | RMSE | R² | Worst cell (MAE) | Baseline MAE |
|---|---|---|---|---|---|---|
| esp32_5 | hist_gb | 21.15 | 27.41 | 0.717 | 25C07 (70.5) | 42.88 |
| esp32_5_analysis | extra_trees | 20.84 | 27.99 | 0.704 | 25C07 (59.8) | 42.88 |
| wide_20 | extra_trees | 23.95 | 30.87 | 0.641 | 25C07 (70.3) | 42.88 |
| full | extra_trees | 24.57 | 31.24 | 0.628 | 25C07 (72.2) | 42.67 |

## soc_dib  (24 cells, 348 spectra)

| Feature set | Best model | MAE (%) | RMSE | R² | Worst cell (MAE) | Baseline MAE |
|---|---|---|---|---|---|---|
| esp32_5 | extra_trees | 7.07 | 11.70 | 0.872 | C26 (28.2) | 28.31 |
| esp32_5_analysis | extra_trees | 5.53 | 9.79 | 0.910 | C26 (27.3) | 28.31 |
| wide_20 | extra_trees | 4.09 | 8.75 | 0.928 | C26 (26.5) | 28.31 |
| full | extra_trees | 1.89 | 4.88 | 0.978 | C26 (13.1) | 28.31 |

## soc_eight_cells  (8 cells, 500 spectra)

| Feature set | Best model | MAE (%) | RMSE | R² | Worst cell (MAE) | Baseline MAE |
|---|---|---|---|---|---|---|
| esp32_5 | extra_trees | 9.19 | 13.90 | 0.846 | B05 (15.3) | 30.00 |
| esp32_5_analysis | hist_gb | 11.74 | 17.82 | 0.746 | B05 (23.8) | 30.00 |
| wide_20 | extra_trees | 6.92 | 11.65 | 0.891 | B05 (14.3) | 30.00 |
| full | extra_trees | 6.97 | 11.91 | 0.887 | B05 (14.7) | 30.00 |

## soh_cambridge  (12 cells, 2444 spectra)

| Feature set | Best model | MAE (%) | RMSE | R² | Worst cell (MAE) | Baseline MAE |
|---|---|---|---|---|---|---|
| esp32_5 | extra_trees | 4.32 | 5.96 | 0.551 | 25C07 (12.1) | 6.85 |
| esp32_5_analysis | extra_trees | 3.61 | 5.56 | 0.609 | 25C07 (11.0) | 6.85 |
| wide_20 | extra_trees | 4.12 | 5.84 | 0.570 | 25C07 (12.2) | 6.85 |
| full | extra_trees | 4.61 | 6.11 | 0.525 | 25C07 (12.3) | 6.83 |

## soh_dib  (24 cells, 348 spectra)

| Feature set | Best model | MAE (%) | RMSE | R² | Worst cell (MAE) | Baseline MAE |
|---|---|---|---|---|---|---|
| esp32_5 | extra_trees | 1.43 | 1.95 | 0.928 | C32 (3.7) | 6.69 |
| esp32_5_analysis | extra_trees | 1.22 | 1.69 | 0.946 | C02 (2.9) | 6.69 |
| wide_20 | extra_trees | 1.47 | 2.11 | 0.916 | C32 (5.2) | 6.69 |
| full | gpr | 1.68 | 2.25 | 0.904 | C26 (4.2) | 6.69 |

## soh_eight_cells  (8 cells, 500 spectra)

| Feature set | Best model | MAE (%) | RMSE | R² | Worst cell (MAE) | Baseline MAE |
|---|---|---|---|---|---|---|
| esp32_5 | extra_trees | 1.70 | 2.46 | 0.842 | B07 (2.9) | 5.31 |
| esp32_5_analysis | hist_gb | 1.79 | 2.51 | 0.835 | B07 (3.1) | 5.31 |
| wide_20 | extra_trees | 1.40 | 2.02 | 0.893 | B07 (2.7) | 5.31 |
| full | extra_trees | 1.40 | 2.05 | 0.890 | B07 (2.7) | 5.31 |
