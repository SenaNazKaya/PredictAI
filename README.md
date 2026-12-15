# PredictAI

### Deep Learning-Based Aircraft Engine Predictive Maintenance

PredictAI is an academic deep learning project designed
to estimate the Remaining Useful Life (RUL) of aircraft
engines using the NASA C-MAPSS FD001 dataset.

## Final Model Performance

| Metric | V12 GRU Ensemble |
|---|---:|
| MAE | 11.1846 |
| RMSE | 15.0286 |
| R² | 0.8692 |
| NASA Score | 364.75 |

Results are based on uncapped RUL evaluation.

## Key Features

- Remaining Useful Life prediction
- 57 engineered input features
- Multi-seed GRU ensemble
- Engine-level GroupKFold cross-validation
- LSTM, GRU, CNN and Attention experiments
- Optuna hyperparameter optimization
- Bootstrap confidence intervals
- Interactive Streamlit dashboard
- Real-time local model inference
- Sensor visualization and error analysis

## Technology Stack

Python, TensorFlow, Keras, Scikit-learn,
Pandas, NumPy, Streamlit, Plotly and Optuna.

## Installation

Clone the repository:

    git clone https://github.com/SenaNazKaya/PredictAI.git
    cd PredictAI

Create a virtual environment:

    python -m venv .venv
    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

Run the application:

    python -m streamlit run app.py

## Dataset

NASA C-MAPSS FD001:
- 100 training engines
- 100 test engines
- 21 sensor measurements
- 3 operational settings

## Research Limitations

This project uses simulated engine degradation data.
Repeated evaluation on FD001 limits the independence
of the reported test results.

This application is an academic research prototype,
not a certified aviation maintenance system.

## Author

Sena Naz Kaya

Deep Learning Course Project — 2026
