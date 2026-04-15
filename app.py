import os
import glob
import textwrap
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from hw4_utils import (
    get_pipeline_registry,
    load_default_feature_csv,
    run_selected_pipelines,
    compute_feature_summary,
    compute_pca_projection,
    FEATURE_ENGINEERING_NOTES,
    HW4_ANALYSIS_TEXT
)

st.set_page_config(page_title="HW4 Manufacturing Classification App", layout="wide")

st.title("HW4 Manufacturing Classification App")
st.caption("Enhanced feature matrix explorer and model runner for feasible vs. infeasible classification.")

# ---------------------------
# Data loading
# ---------------------------
df_features, loaded_path, load_message = load_default_feature_csv()

with st.sidebar:
    st.header("Data Source")
    if df_features is not None:
        st.success(f"Auto-loaded CSV from: {loaded_path}")
    else:
        st.warning(load_message or "No default CSV found.")
        uploaded = st.file_uploader("Upload a feature CSV", type=["csv"])
        if uploaded is not None:
            df_features = pd.read_csv(uploaded)
            loaded_path = "uploaded file"
            st.success("Loaded uploaded CSV.")

if df_features is None:
    st.stop()

required_cols = {"label"}
missing_required = required_cols - set(df_features.columns)
if missing_required:
    st.error(f"CSV is missing required columns: {sorted(missing_required)}")
    st.stop()

if "class_name" not in df_features.columns:
    df_features["class_name"] = df_features["label"].map({1: "feasible", 0: "infeasible"}).fillna("unknown")

drop_cols_default = ["file_name", "label", "class_name"]
feature_cols = [c for c in df_features.columns if c not in drop_cols_default]

registry = get_pipeline_registry(random_seed=42, n_features=len(feature_cols))

tab1, tab2, tab3 = st.tabs(["Features & Data Visualization", "Model Runner", "HW 4 Analysis Answers"])

# ---------------------------
# Tab 1
# ---------------------------
with tab1:
    st.subheader("Loaded Feature Matrix")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(df_features))
    c2.metric("Usable Features", len(feature_cols))
    c3.metric("Source", loaded_path)

    st.markdown("### Feature List")
    st.dataframe(pd.DataFrame({"feature_name": feature_cols}), width="stretch", hide_index=True)

    st.markdown("### Dataset Preview")
    st.dataframe(df_features.head(20), width="stretch", hide_index=True)

    st.markdown("### Class Balance")
    class_counts = df_features["class_name"].value_counts().rename_axis("class_name").reset_index(name="count")
    st.dataframe(class_counts, width="stretch", hide_index=True)

    st.markdown("### Feature Summary")
    summary_df = compute_feature_summary(df_features, feature_cols)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    st.markdown("### Data Visualizations")
    viz_col1, viz_col2 = st.columns(2)

    with viz_col1:
        hist_feature = st.selectbox("Select a feature for histogram", feature_cols, index=0)
        fig, ax = plt.subplots(figsize=(7,4))
        for cls, grp in df_features.groupby("class_name"):
            ax.hist(grp[hist_feature].dropna(), bins=20, alpha=0.5, label=cls)
        ax.set_title(f"Histogram of {hist_feature}")
        ax.set_xlabel(hist_feature)
        ax.set_ylabel("Count")
        ax.legend()
        st.pyplot(fig, clear_figure=True)

    with viz_col2:
        box_feature = st.selectbox("Select a feature for boxplot", feature_cols, index=min(1, len(feature_cols)-1))
        fig, ax = plt.subplots(figsize=(7,4))
        groups = [df_features.loc[df_features["class_name"] == cls, box_feature].dropna().values for cls in sorted(df_features["class_name"].unique())]
        labels = sorted(df_features["class_name"].unique())
        ax.boxplot(groups, tick_labels=labels)
        ax.set_title(f"Boxplot of {box_feature} by Class")
        ax.set_ylabel(box_feature)
        st.pyplot(fig, clear_figure=True)

    st.markdown("### PCA Projection")
    pca_df = compute_pca_projection(df_features, feature_cols)
    fig, ax = plt.subplots(figsize=(7,5))
    for cls, grp in pca_df.groupby("class_name"):
        ax.scatter(grp["PC1"], grp["PC2"], label=cls, alpha=0.75)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("2D PCA Projection of Enhanced Feature Matrix")
    ax.legend()
    st.pyplot(fig, clear_figure=True)

    st.markdown("### Feature Engineering Notes")
    st.write(FEATURE_ENGINEERING_NOTES)

# ---------------------------
# Tab 2
# ---------------------------
with tab2:
    st.subheader("Pipeline Catalog and Model Runner")
    st.write("The registry below exposes 70 named pipeline options. Select any subset to run.")

    pipeline_table = pd.DataFrame([
        {"pipeline_name": name, "description": meta["description"]}
        for name, meta in registry.items()
    ])
    st.dataframe(pipeline_table, width="stretch", hide_index=True)

    default_active = [
        "01_logreg_l2_std",
        "10_ridge_std",
        "18_linear_svc_std",
        "21_svc_rbf_c1",
        "31_knn_5_std",
        "48_decision_tree_default",
        "54_random_forest_300",
        "59_extra_trees_300",
        "63_gradient_boosting_200",
        "68_mlp_small",
    ]
    selected_pipelines = st.multiselect(
        "Choose pipelines to run",
        options=list(registry.keys()),
        default=default_active
    )

    test_size = st.slider("Test set fraction", min_value=0.20, max_value=0.40, value=0.30, step=0.05)
    random_seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

    if st.button("Run selected pipelines", type="primary", use_container_width=True):
        if not selected_pipelines:
            st.warning("Select at least one pipeline.")
        else:
            with st.spinner("Training and evaluating selected pipelines..."):
                results_df, run_artifacts = run_selected_pipelines(
                    df_features=df_features,
                    registry=registry,
                    selected_pipelines=selected_pipelines,
                    feature_cols=feature_cols,
                    test_size=test_size,
                    random_seed=random_seed,
                )

            st.markdown("### Ranked Results")
            st.dataframe(results_df, width="stretch", hide_index=True)

            st.markdown("### Metric Comparison")
            metric_names = ["f1_score", "precision_class1", "recall_class1", "accuracy"]
            chosen_metric = st.selectbox("Metric to visualize", metric_names, index=0)
            fig, ax = plt.subplots(figsize=(9,4))
            ax.bar(results_df["pipeline_name"], results_df[chosen_metric])
            ax.set_title(f"{chosen_metric} by Pipeline")
            ax.set_ylabel(chosen_metric)
            ax.tick_params(axis="x", rotation=75)
            st.pyplot(fig, clear_figure=True)

            st.markdown("### Confusion Matrices")
            chosen_cm = st.selectbox("Choose a pipeline for confusion matrix", results_df["pipeline_name"].tolist())
            artifact = run_artifacts[chosen_cm]
            cm = artifact["confusion_matrix"]
            fig, ax = plt.subplots(figsize=(4,4))
            im = ax.imshow(cm)
            ax.set_xticks([0,1])
            ax.set_yticks([0,1])
            ax.set_xticklabels(["pred 0", "pred 1"])
            ax.set_yticklabels(["true 0", "true 1"])
            ax.set_title(f"Confusion Matrix: {chosen_cm}")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, cm[i, j], ha="center", va="center")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            st.pyplot(fig, clear_figure=True)

            st.markdown("### Classification Report")
            st.text(artifact["classification_report"])

# ---------------------------
# Tab 3
# ---------------------------
with tab3:
    st.subheader("HW 4 Analysis Answers")
    st.markdown(HW4_ANALYSIS_TEXT)
