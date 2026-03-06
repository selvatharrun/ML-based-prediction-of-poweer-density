# ML-Based Prediction of Power Density in S–CuO Composite Membrane Electrochemical Cells

## Overview

This project uses **machine learning (linear regression)** to predict the **power density** of a microbial fuel cell (MFC) system that employs a sulfonated copper oxide (S–CuO) composite membrane. The goal is to model the relationship between experimentally measured electrochemical parameters — primarily voltage — and the resulting power density output (in mW/m²).

This work accompanies a research paper and is designed so that anyone with basic Python knowledge can reproduce the analysis.

---

## Background & Motivation

### What is a Microbial Fuel Cell (MFC)?

A microbial fuel cell is a bio-electrochemical device that generates electricity by harnessing the metabolic activity of microorganisms. Bacteria at the anode break down organic matter, releasing electrons that flow through an external circuit to the cathode, producing electrical power.

### What is an S–CuO Composite Membrane?

The **S–CuO (sulfonated copper oxide) composite membrane** serves as the proton exchange membrane (PEM) in the MFC. It separates the anode and cathode chambers while allowing protons (H⁺ ions) to pass through. The quality of this membrane directly affects cell voltage and, consequently, power output.

### Why Predict Power Density with Machine Learning?

Power density is a key performance metric for MFCs. Traditionally, it is calculated from measured voltage and resistance using known formulas (P = V²/R). However, building a predictive model allows researchers to:

- **Validate experimental data** — A high-accuracy model confirms that the measured data follows expected physical relationships.
- **Identify dominant variables** — Regression coefficients quantify how strongly each parameter influences power density.
- **Enable rapid estimation** — Once trained, the model can predict power density from new voltage measurements without manual calculation.
- **Support research communication** — A trained model with interpretable coefficients provides clear, publishable evidence of the voltage–power relationship.

---

## What This Code Does (Step by Step)

The Jupyter notebook (`test1.ipynb`) performs the following analysis pipeline:

### Step 1 — Load & Inspect the Dataset
Reads the experimental CSV data file (`Power density S-CuO - PD.csv`) and displays all available columns so you can understand the raw dataset structure.

### Step 2 — Identify Derived vs. Independent Variables
The dataset contains many columns, but several are **derived** (calculated from other columns). For example:
- `Current (I)` = Voltage / Resistance
- `Power *(watt)` = Voltage × Current
- `Areal Power density` = Power / Area

These derived columns are **removed** to avoid data leakage (the model would trivially "learn" a formula rather than a true predictive relationship). Only the primary measured/independent variables are retained.

### Step 3 — Clean the Data
Selects the relevant columns, converts them to numeric types, and drops any rows with missing values. The final cleaned dataset contains:

| Column | Description | Type |
|---|---|---|
| `cc` | Sample/measurement identifier | Index |
| `Voltage (V)` | Measured open-circuit or operating voltage | **Variable** |
| `Resistance (Ω)` | External load resistance (constant: 500 Ω) | Constant |
| `Area (membrane)` | Membrane area (constant: 2.68 cm²) | Constant |
| `Volume` | Cell volume (constant: 300 mL) | Constant |
| `Power density (mW/m²)` | Target power density to predict | **Target** |

> **Key insight:** Since resistance, area, and volume are constants across all samples, **voltage is the only truly varying independent variable**. The model uses voltage alone as its input feature.

### Step 4 — Train a Linear Regression Model
- Splits data into **80% training** and **20% testing** sets (with `random_state=42` for reproducibility).
- Fits a **scikit-learn `LinearRegression`** model on the training data.
- Evaluates model performance using:
  - **R² Score** — How much variance in power density the model explains (1.0 = perfect).
  - **RMSE (Root Mean Squared Error)** — Average prediction error in mW/m².

### Step 5 — Extract & Display Coefficients
Prints the learned regression equation in the form:

```
Power Density (mW/m²) = coefficient × Voltage + intercept
```

### Step 6 — Physical Interpretation
Provides a detailed physical interpretation of the regression coefficients:
- **Voltage coefficient** — How much power density changes per 1 V increase in voltage.
- **Intercept** — The theoretical (extrapolated) power density at zero voltage, indicating activation losses in the system.

---

## Prerequisites

### Software Requirements

| Software | Version | Purpose |
|---|---|---|
| **Python** | 3.8 or higher | Programming language |
| **pip** | Latest | Python package manager |
| **Jupyter Notebook** or **VS Code** | Any recent version | To run the `.ipynb` notebook |

### Python Libraries

All required libraries are listed in `requirements.txt`:

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | Linear regression model, train/test split, evaluation metrics |
| `matplotlib` | Plotting (available for visualization if needed) |
| `tensorflow` | Deep learning framework (available for future model extensions) |

### Knowledge Prerequisites

To fully understand this project, familiarity with the following concepts is helpful:

- **Basic Python** — Variables, functions, importing libraries.
- **Pandas DataFrames** — Tabular data structures in Python.
- **Linear Regression** — A statistical method that models the relationship between a dependent variable and one or more independent variables as a straight line ($y = mx + b$).
- **R² Score** — A value between 0 and 1 indicating how well the model fits the data. An R² of 0.95 means the model explains 95% of the variance.
- **RMSE** — Root Mean Squared Error; measures average prediction error in the same units as the target variable.

---

## How to Use This Code

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/ML-based-prediction-of-poweer-density.git
cd ML-based-prediction-of-poweer-density
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Open the Notebook

**Option A — VS Code (recommended):**
Open the folder in VS Code. Open `test1.ipynb`. Make sure you have the Jupyter extension installed.

**Option B — Jupyter Notebook:**
```bash
jupyter notebook test1.ipynb
```

### 4. Run All Cells

Execute each cell sequentially from top to bottom (or use "Run All"). The cells are ordered as a pipeline — each step depends on the previous one.

### 5. Interpret the Results

After running all cells, you will see:
- The cleaned dataset summary and statistics.
- Training and testing R² scores and RMSE values.
- The learned linear regression equation with coefficient values.
- A physical interpretation of what the coefficients mean in the context of the S–CuO MFC system.

---

## Project File Structure

```
ML-based-prediction-of-poweer-density/
│
├── Power density S-CuO - PD.csv   # Raw experimental dataset
├── test1.ipynb                     # Main analysis notebook (run this)
├── requirements.txt                # Python dependencies
└── README.md                       # This documentation file
```

---

## Dataset Description

The dataset (`Power density S-CuO - PD.csv`) contains experimental measurements from an S–CuO composite membrane microbial fuel cell. Each row represents a single experimental measurement under specific conditions.

**Key columns used in the analysis:**

- **Voltage (V):** The voltage output measured across the external load resistor. This is the primary independent variable since it varies across experiments.
- **Resistance (Ω):** The fixed external load resistance of 500 Ω used in all experiments.
- **Area (membrane):** The membrane surface area (2.68 cm²), constant across all tests.
- **Volume:** The cell chamber volume (300 mL), constant across all tests.
- **Power density (mW/m²):** The areal power density — the target variable the model learns to predict.

---

## Methodology Summary

The analysis uses **Ordinary Least Squares (OLS) Linear Regression** from scikit-learn.

**Why linear regression?**

In theory, the relationship between voltage and power density is quadratic ($P = V^2 / R$). However, within the narrow operational voltage range of the S–CuO MFC, a linear approximation provides a valid and interpretable fit. Linear regression also yields a simple, explainable equation — important for a research paper where interpretability matters more than marginal accuracy gains from complex models.

**Why only voltage as a feature?**

Although the dataset includes resistance, membrane area, and cell volume, these values are **constant** across all experiments (500 Ω, 2.68 cm², 300 mL respectively). Including constant-valued features in a regression model provides no predictive information and can cause numerical issues. Therefore, **voltage is the sole input feature**.

---

## Reproducing Results

To ensure reproducibility, the train-test split uses `random_state=42`. Running the notebook on the same dataset will always produce the same model coefficients, R² scores, and RMSE values.

---

## License

This project is part of an academic research effort. Please cite the associated research paper if you use this code or methodology in your own work.
