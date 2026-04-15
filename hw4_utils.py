import os
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.linear_model import (
    LogisticRegression, RidgeClassifier, SGDClassifier,
    PassiveAggressiveClassifier, Perceptron
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier,
    AdaBoostClassifier, BaggingClassifier
)
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

FEATURE_ENGINEERING_NOTES = """
This app uses the enhanced feature matrix rather than raw point-cloud plots. The feature space includes global statistics,
radial distribution summaries, covariance eigenvalue descriptors, aspect ratios, density proxies, cross-section profile features,
and multi-scale local PCA features such as linearity, planarity, scattering, roughness, and build-direction proxies.
"""

HW4_ANALYSIS_TEXT = """
### Summary of the Modeling Results

The enhanced feature extraction, substrate filtering, and balanced 100/100 subset made the classification problem more structurally learnable.
Compared with the earlier baseline runs, the newer results showed that nonlinear models such as the RBF SVM, Gradient Boosting, Random Forest,
and Extra Trees all performed competitively, suggesting that the richer feature representation improved class separability and reduced reliance
on one specific model family.

The strongest pipelines typically balanced recall for the feasible class with improved symmetry in the confusion matrices. This indicates that the
post-processing steps removed some of the noise and redundancy present in the original point-cloud-derived dataset. The outcome is not simply higher
headline accuracy, but more stable and interpretable behavior across multiple model classes.

### Notes for Homework Interpretation

- Full-data models can achieve strong F1 scores but may still be biased toward the majority or easier-to-detect class.
- Balanced subsetting does not guarantee higher F1, but it often improves class symmetry and minority-class coverage.
- Enhanced feature engineering can make the decision boundary more informative, which helps both linear and nonlinear classifiers.
- For this problem, nonlinear pipelines remain the strongest overall choices.
"""

def load_default_feature_csv():
    env_path = os.environ.get("HW4_DEFAULT_FEATURE_CSV")
    candidate_paths = []
    if env_path:
        candidate_paths.append(env_path)

    candidate_paths.extend([
        "enhanced_features_subset_100_100.csv",
        "data/enhanced_features_subset_100_100.csv",
        "data/features/enhanced_features_subset_100_100.csv",
    ])
    candidate_paths.extend(glob.glob("*.csv"))
    candidate_paths.extend(glob.glob("data/*.csv"))
    candidate_paths.extend(glob.glob("data/features/*.csv"))

    seen = set()
    for path in candidate_paths:
        if path in seen:
            continue
        seen.add(path)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                return df, path, None
            except Exception as e:
                last_error = str(e)

    return None, None, "No readable default feature CSV found in the repository."

def compute_feature_summary(df_features, feature_cols):
    rows = []
    for col in feature_cols:
        s = df_features[col]
        rows.append({
            "feature_name": col,
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "mean": float(np.nanmean(s)) if np.issubdtype(s.dtype, np.number) else np.nan,
            "std": float(np.nanstd(s)) if np.issubdtype(s.dtype, np.number) else np.nan,
            "min": float(np.nanmin(s)) if np.issubdtype(s.dtype, np.number) else np.nan,
            "max": float(np.nanmax(s)) if np.issubdtype(s.dtype, np.number) else np.nan,
        })
    return pd.DataFrame(rows)

def compute_pca_projection(df_features, feature_cols):
    X = df_features[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    proj = pca.fit_transform(Xs)
    out = pd.DataFrame({"PC1": proj[:,0], "PC2": proj[:,1], "class_name": df_features["class_name"].values})
    return out

def make_common_preprocessor(scale=True, scaler_type="standard", use_pca=False, pca_n=0.95, use_selectk=False, k=20):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        if scaler_type == "standard":
            steps.append(("scaler", StandardScaler()))
        elif scaler_type == "minmax":
            steps.append(("scaler", MinMaxScaler()))
        elif scaler_type == "robust":
            steps.append(("scaler", RobustScaler()))
    if use_selectk:
        steps.append(("selectk", SelectKBest(score_func=f_classif, k=k)))
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_n)))
    return steps

def make_pipeline_with_model(model, scale=True, scaler_type="standard", use_pca=False, pca_n=0.95, use_selectk=False, k=20):
    steps = make_common_preprocessor(scale=scale, scaler_type=scaler_type, use_pca=use_pca, pca_n=pca_n, use_selectk=use_selectk, k=k)
    steps.append(("clf", model))
    return Pipeline(steps)

def get_pipeline_registry(random_seed=42, n_features=50):
    k10 = min(10, n_features)
    k15 = min(15, n_features)
    k20 = min(20, n_features)
    k25 = min(25, n_features)
    k30 = min(30, n_features)

    registry = {
        "01_logreg_l2_std": {"builder": lambda: make_pipeline_with_model(LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "Logistic Regression with L2 regularization and standard scaling."},
        "02_logreg_l2_minmax": {"builder": lambda: make_pipeline_with_model(LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="minmax"), "description": "Logistic Regression with L2 regularization and MinMax scaling."},
        "03_logreg_l2_robust": {"builder": lambda: make_pipeline_with_model(LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="robust"), "description": "Logistic Regression with L2 regularization and Robust scaling."},
        "04_logreg_l1_std": {"builder": lambda: make_pipeline_with_model(LogisticRegression(max_iter=5000, penalty="l1", solver="liblinear", class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "Sparse Logistic Regression with L1 regularization and standard scaling."},
        "05_logreg_l1_minmax": {"builder": lambda: make_pipeline_with_model(LogisticRegression(max_iter=5000, penalty="l1", solver="liblinear", class_weight="balanced", random_state=random_seed), scale=True, scaler_type="minmax"), "description": "Sparse Logistic Regression with L1 regularization and MinMax scaling."},
        "06_logreg_l1_robust": {"builder": lambda: make_pipeline_with_model(LogisticRegression(max_iter=5000, penalty="l1", solver="liblinear", class_weight="balanced", random_state=random_seed), scale=True, scaler_type="robust"), "description": "Sparse Logistic Regression with L1 regularization and Robust scaling."},
        "07_logreg_l2_pca95": {"builder": lambda: make_pipeline_with_model(LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard", use_pca=True, pca_n=0.95), "description": "Logistic Regression after PCA retaining 95% variance."},
        "08_logreg_l2_selectk20": {"builder": lambda: make_pipeline_with_model(LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard", use_selectk=True, k=k20), "description": "Logistic Regression with SelectKBest feature filtering (k=20)."},
        "09_logreg_l2_selectk30": {"builder": lambda: make_pipeline_with_model(LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard", use_selectk=True, k=k30), "description": "Logistic Regression with SelectKBest feature filtering (k=30)."},
        "10_ridge_std": {"builder": lambda: make_pipeline_with_model(RidgeClassifier(class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "Ridge Classifier with standard scaling."},
        "11_ridge_robust": {"builder": lambda: make_pipeline_with_model(RidgeClassifier(class_weight="balanced", random_state=random_seed), scale=True, scaler_type="robust"), "description": "Ridge Classifier with Robust scaling."},
        "12_sgd_logloss": {"builder": lambda: make_pipeline_with_model(SGDClassifier(loss="log_loss", class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "SGD linear classifier with logistic loss."},
        "13_sgd_hinge": {"builder": lambda: make_pipeline_with_model(SGDClassifier(loss="hinge", class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "SGD linear SVM approximation with hinge loss."},
        "14_sgd_modified_huber": {"builder": lambda: make_pipeline_with_model(SGDClassifier(loss="modified_huber", class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "SGD classifier with modified Huber loss."},
        "15_passive_aggressive": {"builder": lambda: make_pipeline_with_model(PassiveAggressiveClassifier(class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "Passive-Aggressive large-margin linear classifier."},
        "16_perceptron_std": {"builder": lambda: make_pipeline_with_model(Perceptron(class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "Perceptron with standard scaling."},
        "17_perceptron_robust": {"builder": lambda: make_pipeline_with_model(Perceptron(class_weight="balanced", random_state=random_seed), scale=True, scaler_type="robust"), "description": "Perceptron with Robust scaling."},
        "18_linear_svc_std": {"builder": lambda: make_pipeline_with_model(LinearSVC(class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "Linear Support Vector Classifier with standard scaling."},
        "19_linear_svc_robust": {"builder": lambda: make_pipeline_with_model(LinearSVC(class_weight="balanced", random_state=random_seed), scale=True, scaler_type="robust"), "description": "Linear Support Vector Classifier with Robust scaling."},
        "20_linear_svc_selectk20": {"builder": lambda: make_pipeline_with_model(LinearSVC(class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard", use_selectk=True, k=k20), "description": "Linear SVC with SelectKBest feature filtering."},
        "21_svc_rbf_c1": {"builder": lambda: make_pipeline_with_model(SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "RBF-kernel SVM with C=1.0."},
        "22_svc_rbf_c10": {"builder": lambda: make_pipeline_with_model(SVC(kernel="rbf", C=10.0, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "RBF-kernel SVM with stronger margin penalty (C=10)."},
        "23_svc_rbf_minmax": {"builder": lambda: make_pipeline_with_model(SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="minmax"), "description": "RBF-kernel SVM with MinMax scaling."},
        "24_svc_rbf_robust": {"builder": lambda: make_pipeline_with_model(SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="robust"), "description": "RBF-kernel SVM with Robust scaling."},
        "25_svc_rbf_pca95": {"builder": lambda: make_pipeline_with_model(SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard", use_pca=True, pca_n=0.95), "description": "RBF-kernel SVM after PCA retaining 95% variance."},
        "26_svc_poly_deg2": {"builder": lambda: make_pipeline_with_model(SVC(kernel="poly", degree=2, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "Polynomial-kernel SVM of degree 2."},
        "27_svc_poly_deg3": {"builder": lambda: make_pipeline_with_model(SVC(kernel="poly", degree=3, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "Polynomial-kernel SVM of degree 3."},
        "28_svc_sigmoid": {"builder": lambda: make_pipeline_with_model(SVC(kernel="sigmoid", class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard"), "description": "Sigmoid-kernel SVM."},
        "29_svc_rbf_selectk25": {"builder": lambda: make_pipeline_with_model(SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=random_seed), scale=True, scaler_type="standard", use_selectk=True, k=k25), "description": "RBF-kernel SVM with SelectKBest feature filtering."},
        "30_knn_3_std": {"builder": lambda: make_pipeline_with_model(KNeighborsClassifier(n_neighbors=3), scale=True, scaler_type="standard"), "description": "kNN with 3 neighbors and standard scaling."},
        "31_knn_5_std": {"builder": lambda: make_pipeline_with_model(KNeighborsClassifier(n_neighbors=5), scale=True, scaler_type="standard"), "description": "kNN with 5 neighbors and standard scaling."},
        "32_knn_7_std": {"builder": lambda: make_pipeline_with_model(KNeighborsClassifier(n_neighbors=7), scale=True, scaler_type="standard"), "description": "kNN with 7 neighbors and standard scaling."},
        "33_knn_11_std": {"builder": lambda: make_pipeline_with_model(KNeighborsClassifier(n_neighbors=11), scale=True, scaler_type="standard"), "description": "kNN with 11 neighbors and standard scaling."},
        "34_knn_15_std": {"builder": lambda: make_pipeline_with_model(KNeighborsClassifier(n_neighbors=15), scale=True, scaler_type="standard"), "description": "kNN with 15 neighbors and standard scaling."},
        "35_knn_5_minmax": {"builder": lambda: make_pipeline_with_model(KNeighborsClassifier(n_neighbors=5), scale=True, scaler_type="minmax"), "description": "kNN with 5 neighbors and MinMax scaling."},
        "36_knn_11_minmax": {"builder": lambda: make_pipeline_with_model(KNeighborsClassifier(n_neighbors=11), scale=True, scaler_type="minmax"), "description": "kNN with 11 neighbors and MinMax scaling."},
        "37_knn_5_robust": {"builder": lambda: make_pipeline_with_model(KNeighborsClassifier(n_neighbors=5), scale=True, scaler_type="robust"), "description": "kNN with 5 neighbors and Robust scaling."},
        "38_knn_11_robust": {"builder": lambda: make_pipeline_with_model(KNeighborsClassifier(n_neighbors=11), scale=True, scaler_type="robust"), "description": "kNN with 11 neighbors and Robust scaling."},
        "39_knn_5_pca95": {"builder": lambda: make_pipeline_with_model(KNeighborsClassifier(n_neighbors=5), scale=True, scaler_type="standard", use_pca=True, pca_n=0.95), "description": "kNN with 5 neighbors after PCA retaining 95% variance."},
        "40_gaussian_nb_std": {"builder": lambda: make_pipeline_with_model(GaussianNB(), scale=True, scaler_type="standard"), "description": "Gaussian Naive Bayes with standard scaling."},
        "41_gaussian_nb_minmax": {"builder": lambda: make_pipeline_with_model(GaussianNB(), scale=True, scaler_type="minmax"), "description": "Gaussian Naive Bayes with MinMax scaling."},
        "42_gaussian_nb_robust": {"builder": lambda: make_pipeline_with_model(GaussianNB(), scale=True, scaler_type="robust"), "description": "Gaussian Naive Bayes with Robust scaling."},
        "43_bernoulli_nb_minmax": {"builder": lambda: make_pipeline_with_model(BernoulliNB(), scale=True, scaler_type="minmax"), "description": "Bernoulli Naive Bayes after MinMax scaling."},
        "44_lda_std": {"builder": lambda: make_pipeline_with_model(LinearDiscriminantAnalysis(), scale=True, scaler_type="standard"), "description": "Linear Discriminant Analysis with standard scaling."},
        "45_lda_robust": {"builder": lambda: make_pipeline_with_model(LinearDiscriminantAnalysis(), scale=True, scaler_type="robust"), "description": "Linear Discriminant Analysis with Robust scaling."},
        "46_qda_std": {"builder": lambda: make_pipeline_with_model(QuadraticDiscriminantAnalysis(), scale=True, scaler_type="standard"), "description": "Quadratic Discriminant Analysis with standard scaling."},
        "47_qda_robust": {"builder": lambda: make_pipeline_with_model(QuadraticDiscriminantAnalysis(), scale=True, scaler_type="robust"), "description": "Quadratic Discriminant Analysis with Robust scaling."},
        "48_decision_tree_default": {"builder": lambda: make_pipeline_with_model(DecisionTreeClassifier(random_state=random_seed), scale=False), "description": "Decision Tree with default settings."},
        "49_decision_tree_depth3": {"builder": lambda: make_pipeline_with_model(DecisionTreeClassifier(max_depth=3, random_state=random_seed), scale=False), "description": "Decision Tree with max depth 3."},
        "50_decision_tree_depth5": {"builder": lambda: make_pipeline_with_model(DecisionTreeClassifier(max_depth=5, random_state=random_seed), scale=False), "description": "Decision Tree with max depth 5."},
        "51_decision_tree_minleaf5": {"builder": lambda: make_pipeline_with_model(DecisionTreeClassifier(min_samples_leaf=5, random_state=random_seed), scale=False), "description": "Decision Tree with minimum leaf size 5."},
        "52_decision_tree_selectk20": {"builder": lambda: make_pipeline_with_model(DecisionTreeClassifier(random_state=random_seed), scale=False, use_selectk=True, k=k20), "description": "Decision Tree with SelectKBest feature filtering."},
        "53_random_forest_200": {"builder": lambda: make_pipeline_with_model(RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=random_seed), scale=False), "description": "Random Forest with 200 trees."},
        "54_random_forest_300": {"builder": lambda: make_pipeline_with_model(RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=random_seed), scale=False), "description": "Random Forest with 300 trees."},
        "55_random_forest_depth5": {"builder": lambda: make_pipeline_with_model(RandomForestClassifier(n_estimators=300, max_depth=5, class_weight="balanced", random_state=random_seed), scale=False), "description": "Random Forest with 300 trees and max depth 5."},
        "56_random_forest_minleaf5": {"builder": lambda: make_pipeline_with_model(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=random_seed), scale=False), "description": "Random Forest with 300 trees and minimum leaf size 5."},
        "57_random_forest_selectk25": {"builder": lambda: make_pipeline_with_model(RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=random_seed), scale=False, use_selectk=True, k=k25), "description": "Random Forest with SelectKBest feature filtering."},
        "58_extra_trees_200": {"builder": lambda: make_pipeline_with_model(ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=random_seed), scale=False), "description": "Extra Trees with 200 trees."},
        "59_extra_trees_300": {"builder": lambda: make_pipeline_with_model(ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=random_seed), scale=False), "description": "Extra Trees with 300 trees."},
        "60_extra_trees_depth5": {"builder": lambda: make_pipeline_with_model(ExtraTreesClassifier(n_estimators=300, max_depth=5, class_weight="balanced", random_state=random_seed), scale=False), "description": "Extra Trees with 300 trees and max depth 5."},
        "61_extra_trees_selectk25": {"builder": lambda: make_pipeline_with_model(ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=random_seed), scale=False, use_selectk=True, k=k25), "description": "Extra Trees with SelectKBest feature filtering."},
        "62_gradient_boosting_100": {"builder": lambda: make_pipeline_with_model(GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=random_seed), scale=False), "description": "Gradient Boosting with 100 estimators."},
        "63_gradient_boosting_200": {"builder": lambda: make_pipeline_with_model(GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=random_seed), scale=False), "description": "Gradient Boosting with 200 estimators."},
        "64_gradient_boosting_lr01": {"builder": lambda: make_pipeline_with_model(GradientBoostingClassifier(n_estimators=200, learning_rate=0.10, max_depth=3, random_state=random_seed), scale=False), "description": "Gradient Boosting with 200 estimators and learning rate 0.10."},
        "65_adaboost_100": {"builder": lambda: make_pipeline_with_model(AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=random_seed), scale=False), "description": "AdaBoost with 100 estimators."},
        "66_adaboost_200": {"builder": lambda: make_pipeline_with_model(AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=random_seed), scale=False), "description": "AdaBoost with 200 estimators."},
        "67_bagging_tree": {"builder": lambda: make_pipeline_with_model(BaggingClassifier(estimator=DecisionTreeClassifier(random_state=random_seed), n_estimators=100, random_state=random_seed), scale=False), "description": "Bagging ensemble of decision trees."},
        "68_mlp_small": {"builder": lambda: make_pipeline_with_model(MLPClassifier(hidden_layer_sizes=(64,), max_iter=1500, random_state=random_seed), scale=True, scaler_type="standard"), "description": "Small MLP with one hidden layer of 64 neurons."},
        "69_mlp_medium": {"builder": lambda: make_pipeline_with_model(MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1500, random_state=random_seed), scale=True, scaler_type="standard"), "description": "Medium MLP with two hidden layers (128, 64)."},
        "70_mlp_small_robust": {"builder": lambda: make_pipeline_with_model(MLPClassifier(hidden_layer_sizes=(64,), max_iter=1500, random_state=random_seed), scale=True, scaler_type="robust"), "description": "Small MLP with Robust scaling."},
    }
    return registry

def run_selected_pipelines(df_features, registry, selected_pipelines, feature_cols, test_size=0.30, random_seed=42):
    X = df_features[feature_cols].copy()
    y = df_features["label"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )

    results = []
    artifacts = {}
    for name in selected_pipelines:
        pipeline = registry[name]["builder"]()
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        f1 = f1_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, digits=4, zero_division=0)

        results.append({
            "pipeline_name": name,
            "accuracy": acc,
            "precision_class1": precision,
            "recall_class1": recall,
            "f1_score": f1,
            "tn": cm[0, 0],
            "fp": cm[0, 1],
            "fn": cm[1, 0],
            "tp": cm[1, 1],
        })
        artifacts[name] = {"confusion_matrix": cm, "classification_report": report}

    results_df = pd.DataFrame(results).sort_values(by="f1_score", ascending=False).reset_index(drop=True)
    return results_df, artifacts
