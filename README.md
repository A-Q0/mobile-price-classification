# Mobile phone price range classification

Given a phone's specifications, can a classifier place it in the right price range? In our original evaluation, logistic regression classified **392 of 400 phones correctly**. RAM and battery capacity were the two strongest predictors by permutation importance.

[**Try the live Streamlit app**](https://mobile-price-classification-f2z2ncqicmwbww3mg93azu.streamlit.app/) · [Explore the notebook](mobile_price_classification.ipynb) · [View the presentation](presentation.pdf)

## Try a prediction

Choose **Plus**, then increase RAM from 2,048 to 3,584 MB while keeping the other inputs fixed. Watch how the model shifts its prediction from High to Very high. Expand **More specifications** to change the other 16 inputs. The four categories describe relative prices in this dataset, not real-world prices in a specific currency.

## Results

We tuned each model by five-fold cross-validation on 1,600 labeled phones. We ranked models by mean cross-validation macro F1 and measured performance on the same 400 held-out phones for all three models.

| Model | Holdout accuracy | Holdout macro F1 |
| --- | ---: | ---: |
| Logistic regression | 98% | 0.98 |
| Support vector machine | 97.5% | 0.975 |
| K-nearest neighbors | 68.25% | 0.681 |

These rounded figures come from the original course project. The top two models differed by just two correct predictions on this split.

### Where the classifier made mistakes

![Confusion matrix for logistic regression on 400 held-out phones](confusion-matrix.png)

Each category had 100 phones in the evaluation set. All eight errors were between neighboring price ranges. The most common mistake was predicting high instead of medium, which happened three times.

## Data and methods

The [Mobile Price Classification dataset on Kaggle](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification) contains 2,000 labeled phones with 20 input features and another 1,000 phones without labels. Each label represents a price category from 0 (low) to 3 (very high).

1. Check for missing values, duplicates and class imbalance.
2. Derive screen area, RAM per core and combined camera megapixels.
3. Use a stratified 80/20 split with a fixed random seed of 42. Fit the standard scaler inside each cross-validation fold.
4. Compare confusion matrices and estimate feature importance by shuffling one feature at a time.
5. Refit the selected pipeline on all 2,000 labeled examples and export predictions for the separate unlabeled file.

The predictions describe relative price ranges. The dataset does not provide actual retail prices or labels for the separate 1,000 phones, so those rows cannot establish accuracy.

## Run the Streamlit app

After installing the dependencies below, run `python -m streamlit run app.py`. The app loads the trained coefficients and scaling parameters from `model.json`. No dataset download is needed for predictions.

## Run locally

Use Python 3.11 or 3.12 in a virtual environment. From the repository root, run the following commands.

```bash
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab mobile_price_classification.ipynb
```

Run all cells in order. The notebook downloads the dataset using KaggleHub on first use. To use local files, put the original `train.csv` and `test.csv` in a `data/` folder next to the notebook. The final cells write `mobile_price_predictions.csv` with columns `id` and `price_range` and validate the IDs and predicted classes.

## Authors

Abdullah Salem Bin Aqeel and Anas Al-Sulimani developed this project for COCS 443 at King Abdulaziz University.
