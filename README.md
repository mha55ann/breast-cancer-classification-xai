# Explainable AI for Breast Cancer Classification

An independent research portfolio project comparing machine learning models for the classification of benign and malignant breast tumor samples, with reproducible evaluation and explainable AI (XAI).

## Project resources

- [Executed Jupyter notebook](breast-cancer-classification-xai.ipynb)
- [Research report (PDF)](report/research_report.pdf)
- [Editable research report (Word)](report/research_report.docx)
- [Open the notebook in Google Colab](https://colab.research.google.com/github/mha55ann/breast-cancer-classification-xai/blob/main/breast-cancer-classification-xai.ipynb)

The report is an educational, non-peer-reviewed research portfolio report.

## Research question

How do logistic regression, support vector machine (SVM) and random forest compare on malignant-versus-benign classification, and which numerical features influence the selected model?

## Dataset

[Wisconsin Diagnostic Breast Cancer (WDBC)](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-data-set), loaded through scikit-learn.

- 569 samples, 30 numerical input features derived from measurements of cell nuclei.
- 357 benign and 212 malignant samples; malignant is encoded as the positive class (1).
- No missing values or duplicate feature rows were found in the loaded data.
- 455 training records and 114 held-out test records, stratified with random seed 42.

## Methodology

1. Inspect the dataset and perform exploratory analysis on training data.
2. Compare a majority-class dummy baseline, logistic regression, RBF-kernel SVM and random forest (250 trees).
3. Use standardization within the logistic regression and SVM pipelines to prevent data leakage.
4. Select the model by mean malignant-class F1 from stratified five-fold cross-validation on the training set.
5. Refit models on the complete training partition and evaluate the fixed held-out test set.
6. Explain the selected logistic regression model using permutation importance and SHAP LinearExplainer.

## Results

The figures below reproduce the saved Colab notebook outputs, not clinical validation.

| Model | Mean CV F1 | CV F1 SD | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression (selected) | **0.9640** | 0.0231 | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9960 |
| SVM (RBF) | 0.9610 | 0.0092 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9947 |
| Random forest | 0.9461 | 0.0253 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9944 |
| Dummy baseline | 0.0000 | 0.0000 | 0.6316 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

Logistic regression was selected using **training cross-validation**, not test accuracy. The selected model correctly classified 110 of 114 records, including 39 of 42 malignant samples.

### Explainability findings

- **Permutation importance:** worst texture had the largest observed mean decrease in F1 (0.0318), followed by worst concavity (0.0297) and worst symmetry (0.0258).
- **SHAP:** worst texture was also the highest-ranked individual feature by mean absolute SHAP value (about 1.25 in model log-odds units). The saved notebook includes the SHAP bar and beeswarm plots.
- The methods measure different aspects of feature influence, and their rankings are not evidence of causation. Correlated features can affect interpretation.

## Reproduce the experiment

Clone the repository and install the dependencies in a Python environment:

```bash
git clone https://github.com/mha55ann/breast-cancer-classification-xai.git
cd breast-cancer-classification-xai
python -m pip install -r requirements.txt
```

Open `breast-cancer-classification-xai.ipynb` in Google Colab, Jupyter Notebook or VS Code with the Python and Jupyter extensions. Select a Python kernel and run the cells in order. For a local environment, skip the Colab installation cell once dependencies are installed. The core libraries are pinned to the versions recorded in the executed Colab notebook; the SHAP version was not recorded and is intentionally unpinned. Runtime differences may affect numerical results.

No separate dataset download or GPU is required.

## Repository structure

```text
breast-cancer-classification-xai/
├── breast-cancer-classification-xai.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── report/
    ├── research_report.pdf
    └── research_report.docx
```

## Limitations

The dataset is small and historical. No external validation, subgroup analysis, confidence intervals, calibration analysis or clinical threshold optimization was conducted. This is a benchmark classification project, not a clinical screening or diagnosis tool.

## References

- Wolberg et al. (1993). [Breast Cancer Wisconsin (Diagnostic) dataset](https://doi.org/10.24432/C5DW2B).
- Wolberg, Street & Mangasarian (1994). [Machine learning techniques to diagnose breast cancer from image-processed nuclear features](https://pubmed.ncbi.nlm.nih.gov/8168063/).
- Pedregosa et al. (2011). [Scikit-learn: Machine Learning in Python](https://www.jmlr.org/papers/v12/pedregosa11a.html).
- Lundberg & Lee (2017). [A Unified Approach to Interpreting Model Predictions](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).

## Author

Muhammad Hassan
