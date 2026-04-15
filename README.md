# HW4 Manufacturing Classification Streamlit App

This Streamlit app automatically loads the bundled feature CSV from the repository and provides:

1. **Features & Data Visualization**
   - Feature list
   - Dataset preview
   - Class balance
   - Feature summary table
   - Histogram and boxplot by selected feature
   - PCA projection of the enhanced feature matrix

2. **Model Runner**
   - Catalog of 70 pipeline options with descriptions
   - Select and run any subset of pipelines
   - Ranked metrics table
   - F1 / precision / recall / accuracy comparison
   - Confusion matrix and classification report

3. **HW 4 Analysis Answers**
   - Textual homework analysis and interpretation notes

## Important Notes

- This app **does not show raw point-cloud plots**.
- The app is designed to **auto-load the CSV** bundled in the repo:
  - `enhanced_features_subset_100_100.csv`
- If you want a different default file, set the environment variable:
  - `HW4_DEFAULT_FEATURE_CSV`

## Recommended Repo Structure

```text
your-repo/
├── app.py
├── hw4_utils.py
├── requirements.txt
├── README.md
├── enhanced_features_subset_100_100.csv
└── .streamlit/
    └── config.toml
```

## Local Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud

1. Upload these files to GitHub.
2. Create a new app in Streamlit Community Cloud.
3. Point it to `app.py`.
4. Deploy.

Because the CSV is included in the repo, the app should auto-load it without any file upload prompt.

## Troubleshooting

If the app still prompts for upload:
- Confirm the CSV is committed to the same branch Streamlit is deploying.
- Confirm the filename is exactly:
  - `enhanced_features_subset_100_100.csv`
- Check app logs for file-path issues.
