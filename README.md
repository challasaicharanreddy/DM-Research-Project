# Outlier handling for classification

A live Python reproduction of the classification framework proposed by Dash, Behera, Dehuri and Ghosh in *Decision Analytics Journal* (2023). Choose a real dataset and watch Python cap extreme values, fit classifiers, and score their predictions on held-out observations. [Read the research paper](https://doi.org/10.1016/j.dajour.2023.100164).

**[Launch the live demo on Render](https://dm-research-project.onrender.com/)**

For a classroom walkthrough, select **Satellite → With PCA → Run experiment**. Each click starts a fresh Python training job. The browser polls for progress and displays each classifier’s held-out score as it finishes. The Free instance accepts one experiment at a time and may take a moment to wake after inactivity.

### Verified on the public deployment

All nine hosted experiments completed on 1 December 2026. Each of the four datasets returned scores for all four classifiers with PCA enabled and disabled. The ninth experiment produced the ten-fold Diabetes ROC curves.

- **Satellite** scored 1,667 correct predictions out of 2,000 for RBF + TLBO with PCA (83.35%).
- **Forest Cover** used all 581,012 records in both configurations, with 464,810 training rows and 116,202 held-out rows. RBF + TLBO reached 63.70% with PCA and 66.25% without PCA. The server fits large least-squares problems in blocks to limit memory use.

## Run the demo locally

The project was exercised on Windows with Python 3.14. From PowerShell:

```powershell
git clone https://github.com/challasaicharanreddy/DM-Research-Project.git
cd DM-Research-Project
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe benchmark_data.py
.\.venv\Scripts\python.exe visual_demo.py
```

Open [the local demo](http://127.0.0.1:8765/) and leave the terminal running. The dataset download needs an internet connection once. Subsequent runs use the local cache. On macOS or Linux use `.venv/bin/python` in place of the Windows interpreter path. Press Ctrl+C to stop the server.

## A first experiment

In the Satellite experiment, the server reads 6,435 records, uses the official train/test split, and displays an actual capped value. PCA projects 36 inputs onto 12 components. Run **Without PCA** on the same split to compare the configurations in the paper’s Tables 4 and 2. Select **Diabetes ROC** on the Diabetes dataset for the separate ten-fold experiment. Full Forest Cover fits can take several minutes per configuration.

## How the method works

1. Fit feature-wise quartiles on training rows. Cap values beyond the fences at Q1 − 1.5 × IQR and Q3 + 1.5 × IQR. Preserve the rows and labels.
2. Optionally fit PCA on the capped training features and apply the same transformation to the test set.
3. Build a Gaussian radial basis function network. Estimate output weights and bias by least squares against one-hot targets.
4. Use teaching–learning-based optimization (TLBO) to search for centers and widths. The teacher and learner updates retain candidates that reduce training mean squared error.
5. Compare plain RBF, RBF + TLBO, logistic regression and decision tree on identical held-out rows.

## Data and reproduction settings

| Dataset | Source rows | Live experiment |
| --- | ---: | --- |
| [Diabetes](https://www.openml.org/d/37) | 768 | 8 features, 8 PCA components. Numeric zeros retained. |
| [Forest Cover](https://archive.ics.uci.edu/dataset/31/covertype) | 581,012 | Full stratified split. Decode wilderness and soil indicator groups into two category IDs, giving 12 inputs and 6 PCA components. |
| [Satellite](https://archive.ics.uci.edu/dataset/146/statlog%2Blandsat%2Bsatellite) | 6,435 | Official train/test files. 36 features, 12 PCA components. |
| [Arrhythmia](https://archive.ics.uci.edu/dataset/5/arrhythmia) | 452 | 279 features, 157 PCA components. Missing features use training medians, with zero for entirely missing training columns. |

Except for Satellite, live accuracy runs use an approximately 80/20 stratified split with seed 42. The implementation uses 12 RBF centers, 10 TLBO learners and 20 iterations. Logistic regression scales its inputs. The authors leave several training settings and the exact Forest Cover encoding unspecified. Category IDs influence Gaussian distances, so the encoding matters when interpreting results.

## Measured results

Held-out accuracy with capping and PCA, in percent:

| Dataset | Plain RBF | RBF + TLBO | Logistic regression | Decision tree | Paper RBF + TLBO |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diabetes | 76.62 | 74.03 | 79.22 | 67.53 | 98.25 |
| Forest Cover (full live run) | 64.22 | 63.70 | 68.58 | 90.74 | 95.87 |
| Satellite | 82.25 | 83.35 | 83.40 | 84.90 | 92.54 |
| Arrhythmia | 54.35 | 58.70 | 60.87 | 32.61 | 67.03 |

On Satellite, TLBO increased accuracy by 1.10 percentage points in this implementation and 1.18 points in the paper. Absolute accuracies differ. The published figures are comparison targets.

## Command-line experiments

Run these from the project root using the project environment:

```powershell
.\.venv\Scripts\python.exe benchmark.py --download --output benchmark-rerun.json
.\.venv\Scripts\python.exe benchmark.py --datasets satellite --output satellite-results.json
.\.venv\Scripts\python.exe prepare_data.py --demo --components 2 --rbf-centers 12 --tlbo-iterations 20
```

The batch benchmark compares all four combinations of capping and PCA and records accuracies, confusion matrices, training loss, and Diabetes ROC results. Its default Forest Cover experiment uses **54 encoded features and 12,000 training rows**. The flag `--forest-train-limit 0` uses the full training split while retaining the 54-feature representation. Use the live demo to reproduce the 12-input Forest Cover run above. [Saved batch results](benchmark-results.json).

## Project layout

| Files | Purpose |
| --- | --- |
| [visual_demo.py](visual_demo.py), [simulation.html](simulation.html) | Live experiment server, background training jobs and interactive browser demo |
| [render.yaml](render.yaml) | Render Free service configuration, dataset preparation and server startup |
| [benchmark_data.py](benchmark_data.py), [prepare_data.py](prepare_data.py) | Public dataset loading, splitting, IQR handling and PCA |
| [rbf.py](rbf.py), [tlbo.py](tlbo.py) | Gaussian classifier and optimizer |
| [benchmark.py](benchmark.py) | Model comparisons and ROC evaluation |
| [requirements.txt](requirements.txt) | Python dependencies |

If a dataset is missing, run `benchmark_data.py` from the project root. If the browser cannot connect, check the server terminal and open the localhost URL above. During a Forest Cover run, plain RBF finishes first and TLBO reports progress before the final two classifiers fit.
