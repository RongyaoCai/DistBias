# The Procrustean Bed of Time Series: The Optimization Bias of Point-wise Loss

<div align="center">
  <h3>Official Implementation of the Paper</h3>
</div>

## 1. Overview
This repository contains the official code implementation for the paper *The Procrustean Bed of Time Series: The Optimization Bias of Point-wise Loss*. Key contents include:
- Reproducible experiment scripts for 3 mainstream time series tasks: **long-term forecasting**, **imputation**, and **ablation experiments** (stored in `/scripts`).
- Baseline implementations (mostly inherited from iTransformer).
- Custom Harmonized Loss implementation and configuration.

## 2. Harmonized Loss Formulation
The total loss function is defined as a weighted combination of TMSE and Harmonized Loss:
$$
\mathcal{L}_{\text{Total}} = (1 - \alpha) \mathcal{L}_{\text{TMSE}} + \alpha \mathcal{L}_{\text{Harm}}
$$

Specifically, we conduct the Harmonized Loss with $\alpha=1$ to shield the Temporal MSE loss ($\mathcal{L}_{\text{TMSE}}$).

### 2.1 Harmonized Loss (ℓ₁ variant)
$$
\mathcal{L}_{\text{Harm}, \ell_1} = \sum_{k=1}^K (1 + \gamma \bar{f}_k) \| f_k - \hat{f}_k \|_1
$$

### 2.2 Harmonized Loss (ℓ₂ variant)
$$
\mathcal{L}_{\text{Harm}, \ell_2} = \sum_{k=1}^K \left( 1 + \frac{\gamma}{\bar{f}_k + \epsilon} \right) \| f_k - \hat{f}_k \|_2^2
$$

### 2.3 Moving Average Update
The moving average term $\bar{f}_k$ is updated iteratively during training:
$$
\bar{f}_k^{e+1} = \beta \bar{f}_k^e + (1 - \beta) | f_k^{(e)} |
$$

## 3. Code Implementation
### 3.1 Core File Location
Please load data in `data` folder.

The full implementation of Harmonized Loss is in: `utils/HarmNorm.py`.

This module is called during the model training process and can be configured via hyperparameters in `.sh` running scripts.

### 3.2 Key Hyperparameters
You can adjust the following hyperparameters in the experiment scripts (`.sh` files):
- $\alpha$: Weight coefficient of Harmonized Loss (harmnorm_alpha)
- $\gamma$: Sensitivity coefficient (harmnorm_gamma)
- $\beta$: Moving average decay rate (harmnorm_beta)

### 3.3 Selective Parameters
Additional configurable parameters for Harmonized Loss:
___
| Parameter | Options | Description |
|-----------|---------|-------------|
| `norm` | "l1", "l2" | Loss norm type ($\ell_1$, $\ell_2$) |
| `decomp` | "real_imag", "amp_phase", "err_amp_phase", "err_amp", "wavelet" | Signal decomposition method |

Detailed definitions of these parameters are in `utils/HarmNorm.py`.

### 3.4 Initialization Example
The `HarmNorm` class (Harmonized Loss) is initialized in the experiment files for forecasting and imputation tasks:
```python
# File paths: exp/exp_long_term_forecasting.py, exp/exp_imputation.py
harmnorm = HarmNorm(
    alpha=self.args.harmnorm_alpha, beta=self.args.harmnorm_beta,
    gamma=self.args.harmnorm_gamma, norm=self.args.harmnorm_norm,
    decomp=self.args.harmnorm_decomp, wavelet=self.args.harmnorm_wavelet,
    wavelet_j=self.args.harmnorm_wavelet_j, use_harm=self.args.harmnorm_use_harm,
    thresh=self.args.harmnorm_thresh,
).to(self.args.device)
```


# 4. Experiment Results
Statistical results of all experiments are stored in the `statistics` folder, with hierarchical organization:
```mermaid
statistics/
└── {TaskName}/          # e.g., LongTermForecasting, Imputation
    └── HarmNorm/        # Results when loss=HarmNorm
        └── {Model}/     # Results for specific models
```
```mermaid
statistics/
└── {TaskName}/          # e.g., LongTermForecasting, Imputation
    └── {Model}/         # Results for specific models
```


## 5. Acknowledgement
Thank you for your interest in our work!