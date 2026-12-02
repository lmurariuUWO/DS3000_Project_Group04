# DS3000 Project - Group 04: Plant Leaf Disease Classification

## Problem
Predict the plant/disease category of a leaf image using supervised multiclass image classification. Each observation is one image containing exactly one distinct annotated category. Images with no label or with multiple distinct categories are excluded.

## Dataset
- Source: Plant Leaf Diseases, License: CC BY 4.0, Roboflow Universe - https://universe.roboflow.com/college-whx3b/plant-leaf-diseases (dataset #16)

- Version: v10, COCO JSON export

- Provided split: train 3426 / valid 428 / test 428 images (≈80/10/10). We keep this split.

- For raw data download and placement see [`data/README.md`](data/README.md).

## Setup
Python 3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run order
1. Download the dataset and follow `data/README.md` for placement.
2. Open `DS3000_Project_Group04.ipynb`.
3. Kernel $\rightarrow$ Restart & Run All.
4. The finalist is saved to `models/stage2_finalist.joblib`, checked by the smoke-test cell, and then loaded for the single test evaluation. The `models/` folder is not committed. Run the notebook to recreate it.
5. Optional bonus: `mlp_on_pi.py` and `cnn_on_pi.py` run the exported models on a Raspberry Pi with NumPy only (the `.npz` files are created by the notebook).

## Expected runtime
About 50 minutes on a standard laptop CPU for the full notebook. Most of the time goes to the grid searches, especially AdaBoost (about 18 minutes), XGBoost (about 6 minutes) and the CNNs.

## Project stages
| Stage | Lab | Content | Commit |
|---|---|---|---|
| 1 | Lab 5 (Oct 22) | Data cleaning, EDA, split, baselines (Dummy, LR, SVM, KNN) | `1de973e` (tag `stage1`) |
| 2 | Lab 8 (Nov 12) | MLP, Random Forest, XGBoost, AdaBoost, hyperparameter tuning on validation, model selection (finalist: Random Forest) | tag `stage2` |
| 3 | Lab 11 (Dec 3) | CNN, clustering, PCA, final test evaluation (finalist: CNN, test macro-F1 0.1613), failure and robustness analysis, Raspberry Pi deployment | tag `stage3` |

## Final commit
The final submitted commit is tagged `final` in this repository. Its hash is also submitted with the report.
