# SplitProof

**ES / English** · reproducible audit of random-row versus held-out-subject evaluation on UCI HAR.

## Quickstart (ES)

Python 3.10+ recomendado. Instala dependencias con `python -m pip install -r requirements.txt`.

1. Descarga el archivo **UCI HAR Dataset.zip** desde [UCI, dataset 240](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones). El ZIP de UCI contiene otro ZIP con el dataset: extrae primero el archivo descargado en `data/` y después extrae `data/UCI HAR Dataset.zip` también en `data/`. Debe existir `data/UCI HAR Dataset/train/X_train.txt`. El ZIP de SplitProof no incluye ni redistribuye los datos.
2. Ejecuta el benchmark real en CPU: `python -m splitproof.cli --output artifacts/results.json`.
3. Inicia la interfaz/API: `python -m splitproof.web --host 127.0.0.1 --port 8765`; abre `http://127.0.0.1:8765`. JSON: `/api/results`.
4. Pruebas deterministas: `python -m unittest discover -s tests -v`.

La CLI procesa 10.299 ventanas y 561 características, con cinco semillas (11, 23, 37, 51, 79). Usa el mismo pipeline `StandardScaler` + `LogisticRegression(C=1, max_iter=1000, solver=lbfgs)` para ambos esquemas. El escalador se ajusta dentro de cada entrenamiento. El esquema por fila estratifica por actividad; el esquema por sujeto retiene seis de 30 sujetos (20%) completos, con fracción de filas cercana a 20%. Reporta accuracy, balanced accuracy, desviación estándar poblacional, varianza, filas, proporción de prueba, sujetos compartidos y matrices de confusión agrupadas.

## Quickstart (EN)

Requires Python 3.10+. Install with `python -m pip install -r requirements.txt`.

1. Download **UCI HAR Dataset.zip** from [UCI dataset 240](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones). UCI's download contains a second ZIP: extract the downloaded archive under `data/`, then extract `data/UCI HAR Dataset.zip` there too. Confirm that `data/UCI HAR Dataset/train/X_train.txt` exists. The SplitProof ZIP does not include or redistribute dataset files.
2. Run the real CPU benchmark: `python -m splitproof.cli --output artifacts/results.json`.
3. Start the UI/API: `python -m splitproof.web --host 127.0.0.1 --port 8765`; open `http://127.0.0.1:8765`. JSON endpoint: `/api/results`.
4. Deterministic tests: `python -m unittest discover -s tests -v`.

Five fixed seeds (11, 23, 37, 51, 79) compare stratified row splits with six-subject holdouts. Both use the same `StandardScaler` + `LogisticRegression(C=1, max_iter=1000, solver=lbfgs)` pipeline. The scaler is fit on each training fold only. Reported metrics include accuracy, balanced accuracy, population standard deviation and variance, shared subjects, test fraction and pooled confusion counts.

## Interpreting the audit

Windows from a participant can be highly related. Random-row splitting permits a participant to appear in both training and test data; subject holdout prevents that overlap and tests transfer to unseen participants. This is a comparison of split design for one frozen baseline, not proof of deployment performance, a causal estimate of leakage, or a result about all classifiers/devices/populations. Compare the measured output in `artifacts/results.json` after running the benchmark; do not substitute the demonstration image for the generated benchmark.

### Measured run included here

On the full 10,299-row dataset, the five-seed mean accuracy was **98.44%** (population SD **0.09 percentage points**) for row splits and **95.16%** (SD **1.20 pp**) for subject splits, a 3.28 pp gap. Balanced accuracy was **98.52%** versus **95.22%**. The mean test-set shares were **20.00%** and **19.56%**. Row splits shared all 30 participants between training and test on average; subject splits shared **0**. These numbers describe only this measured baseline and its fixed seeds. Full seed-level metrics and pooled confusion counts are in `artifacts/results.json`.

## Data attribution and license

Dataset: Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C54S4K](https://doi.org/10.24432/C54S4K). Dataset license stated by UCI: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). UCI describes 30 volunteers, six activities, 10,299 observations, and preprocessed 561-feature windows. Cite UCI and the authors when using the data. The dataset is not included in this project archive; download it from UCI and review its current terms before use.

## Code license

Original SplitProof code is MIT licensed; see [LICENSE](LICENSE). This code license does not cover the separately licensed UCI data.
