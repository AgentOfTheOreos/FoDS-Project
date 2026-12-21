# Bike-Rental Forecast Dashboard

This Foundations of Data Science project replays hourly bike-rental forecasts
using a seasonal baseline, Ridge, Lasso, Poisson and Bayesian linear regression.
The dashboard loads saved models and results without fitting them again.

## Setup on Windows

The project was tested with Python 3.15.3. Install Git and Python, then open
the project folder in VS Code. In its PowerShell terminal, run

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Stop the server with Ctrl+C.
These commands use the virtual environment directly, so activation is optional.

## Data and saved results

The hourly source file is [data/raw/hour.csv](data/raw/hour.csv), with attribution
in [data/raw/Readme.txt](data/raw/Readme.txt). If it is absent, download the
[UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
and place `hour.csv` in `data/raw/`.

Fanaee-T and Gama, *Event labeling combining ensemble detectors and background
knowledge*, DOI [10.1007/s13748-013-0040-3](https://doi.org/10.1007/s13748-013-0040-3).

The supplied [outputs](outputs/) contain the saved models, preprocessing,
configuration, forecasts, scores and diagnostic tables. To regenerate them
from the source data, run the following in order. This overwrites the generated
results and may take some time depending on the machine.

```powershell
.\.venv\Scripts\python.exe data.py
.\.venv\Scripts\python.exe features.py
.\.venv\Scripts\python.exe train_evaluate.py
```

The final command fits and selects models using the chronological training and
validation periods, evaluates the frozen models on the test period, and writes
the diagnostic tables and fit timings. The timing table measures one fit per
selected configuration on prepared training data, excluding search and scoring.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s checks -v
```

The checks cover time availability, missing history, training-only preprocessing,
saved forecast agreement, point scores and uncertainty calculations.

## Code

* `data.py` audits the hourly observations.
* `features.py` builds timestamp-based inputs and applies saved preprocessing.
* `models.py` fits and evaluates the five forecasting methods.
* `train_evaluate.py` selects and saves models, with diagnostics in `diagnostics.py`.
* `dashboard_data.py` loads saved results and replays a single forecast.
* `app.py` provides the four dashboard screens.
* `checks/` contains executable verification tests.

See the [Streamlit documentation](https://docs.streamlit.io/) for the dashboard framework.
