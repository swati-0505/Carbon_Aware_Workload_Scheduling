# Carbon-Aware Workload Scheduling

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

An end-to-end research project comparing carbon-aware scheduling strategies for the Indian and UK electricity grids. The project combines data processing, carbon-intensity forecasting, workload scheduling, reinforcement learning, result generation, and an interactive Streamlit dashboard.

## Research objective

The project evaluates whether delaying flexible workloads can reduce electricity-related carbon emissions on grids with different carbon profiles.

Primary research questions:

1. How much CO₂ can carbon-aware scheduling reduce for India and the UK?
2. How does grid variability affect potential savings?
3. How much does forecast accuracy improve scheduling decisions?

## Key results

### Forecast accuracy: 2023 holdout

| Region | Horizon | Tuned blend MAE | XGBoost MAE | Paper-style ensemble MAE |
|---|---:|---:|---:|---:|
| India | 1 hour | 3.62 | 3.70 | 11.89 |
| India | 6 hours | 8.25 | 8.76 | 17.89 |
| India | 24 hours | 9.42 | 10.40 | 17.62 |
| UK | 1 hour | 6.17 | 6.58 | 15.36 |
| UK | 6 hours | 23.83 | 26.87 | 29.55 |
| UK | 24 hours | 39.32 | 45.35 | 44.66 |

The validation-tuned blend achieved the lowest MAE across all reported region-horizon combinations. The paper-style LSTM-XGBoost ensemble is included as a methodological comparison.

### Forecast-informed scheduling

For the main scenario with 60% flexible jobs and 24 hours of maximum delay:

| Region | Threshold | Seasonal 24-hour forecast | Tuned ML blend | Perfect-foresight oracle |
|---|---:|---:|---:|---:|
| India | 2.65% | 3.94% | 3.85% | 4.14% |
| UK | 5.13% | 5.75% | 8.24% | 14.02% |

Values represent percentage emission savings relative to immediate scheduling.

### India: scheduling policy comparison

For the 60% flexible-workload, 24-hour-delay scenario:

| Policy | Emission savings vs. immediate scheduling |
|---|---:|
| Run immediately | 0.00% |
| Threshold rule | 2.65% |
| Previous-day forecast | 3.94% |
| Validation-tuned blend | 3.85% |
| Q-learning | 2.92% |
| Perfect-foresight oracle | 4.14% |

The previous-day and tuned ML forecasts outperform the threshold and Q-learning policies in this scenario. The perfect-foresight oracle remains the upper reference bound.

#### Dashboard views

![Grid intelligence dashboard](results/screenshots/grid-intelligence-dashboard.png)

![India scheduling policy comparison](results/screenshots/india-policy-comparison.png)

## Methods

### Data

- **India:** hourly generation-mix data converted to estimated carbon intensity using fixed source-specific emission factors.
- **UK:** hourly carbon-intensity data from the Carbon Intensity API.
- **Study period:** September 2021–December 2023.
- **Forecast holdout:** 2023, evaluated chronologically.

### Scheduling policies

- **Baseline:** starts every job immediately.
- **Threshold:** uses recent carbon-intensity percentiles to select cleaner periods.
- **Seasonal forecasts:** uses previous-day or previous-week carbon intensity.
- **ML forecast:** uses a validation-tuned blend of gradient boosting and baseline forecasts.
- **Q-learning:** uses a tabular reinforcement-learning policy as an additional benchmark.
- **Oracle:** uses perfect future information and represents an upper reference bound.

Emissions are always calculated using actual carbon intensity, never forecast values.

## Project structure

```
.
├── app.py                  # Streamlit dashboard
├── data/                   # Source and processed data
├── notebooks/              # Data analysis and model-development notebooks
├── results/
│   ├── figures/            # Generated charts
│   ├── tables/             # Generated result tables
│   └── *.csv               # Raw experiment outputs
├── src/
│   ├── data/               # Cleaning and carbon-intensity derivation
│   ├── forecasting/        # Baselines and forecasting models
│   ├── scheduling/         # Scheduling and Q-learning policies
│   ├── simulation/         # End-to-end scheduling experiments
│   ├── analysis/           # Figure and table generation
│   └── utils/              # Shared metrics and configuration
├── tests/                  # Automated tests
└── requirements.txt
```

## Setup

Python 3.11 is recommended.

```powershell
cd D:\Carbon_Aware_Workload_Scheduling
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the project

### Scheduling simulation

```powershell
python main.py simulate
```

### Forecast evaluation

```powershell
python -m src.forecasting.evaluate_forecast
```

### Forecast-informed scheduling

```powershell
python -m src.simulation.forecast_scheduling
```

### Q-learning scheduler

```powershell
python -m src.scheduling.rl_scheduler --episodes 60000
```

### Results dashboard

```powershell
python -m streamlit run app.py
```

Open `http://localhost:8501` in a browser.

### Generate figures and tables

```powershell
python -m src.analysis.figures
```

### Run tests

```powershell
python -m pytest -q
```

## Reproducibility

The synthetic workload can be replaced with an external CSV containing `arrival`, `duration`, and `power_kw` columns:

```powershell
python -m src.simulation.simulator --workload-csv data/workloads/trace.csv
```

Optional weather, temperature, or market-price features can be supplied as an hourly CSV at `data/processed/{region}_external.csv` with a `timestamp` column and numeric feature columns.

## Limitations

- The default workload trace is synthetic.
- India carbon intensity is estimated rather than measured.
- Missing and invalid observations are handled during data cleaning.
- The paper-style model is an adaptation, not an exact reproduction, because the original region, price, temperature, and workload datasets are unavailable.
- Forecast and scheduling conclusions are based on a study of only India and the UK.

## License

This project is licensed under the MIT License.