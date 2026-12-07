# Privacy-Preserving Federated Learning for Parkinson's Tremor Detection

University AI course project. A 1D-CNN detects Parkinson's disease from smartphone
motion data (mPower rest recordings), trained with Federated Averaging (20 simulated
clients, IID and non-IID) and differential privacy (DP-SGD with Opacus).

**Main results (test macro-F1):** centralized CNN 0.647 · FedAvg IID 0.655 ·
FedAvg non-IID (α = 0.1) 0.585 · FedAvg + DP at ε ≈ 7.3: 0.598 · at ε ≈ 3.1: 0.557

## Data
The mPower data is not included in this repository. Access is controlled:
register on Synapse and request access to the mPower Public Researcher Portal
(https://www.synapse.org/mPower). The notebook downloads the data itself
using your Synapse personal access token.

## How to run
Open `Parkinson_FL_DP_mPower.ipynb` in Jupyter or Google Colab and run all cells.
Requirements: Python 3.11, PyTorch, Opacus, scikit-learn, SciPy, pandas,
matplotlib, synapseclient, onnx, onnxruntime.
