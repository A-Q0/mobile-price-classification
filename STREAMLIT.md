# Phone price classifier

The Streamlit app predicts one of four relative price categories. Open **More specifications** to edit all 20 inputs. The four sample configurations are hypothetical. Use **Plus** to reset the controls.

## Run locally

Use Python 3.11 or 3.12 and run these commands from the folder containing app.py.

```bash
python -m pip install streamlit==1.51.0
python -m streamlit run app.py
```

The interactive app uses only Streamlit and the Python standard library. Keep model.json next to app.py. No CSV, account, API key or network connection is needed for inference.

## Add to the repository

Upload these files to the root of A-Q0/mobile-price-classification on main. The supplied requirements.txt includes the notebook dependencies plus Streamlit. If you have already edited that file, keep your edits and append the Streamlit line instead. Keep the existing notebook and README.

In Streamlit Community Cloud, choose **Create app**, use the public repository, choose **main** and enter **app.py**. Select Python 3.12 in Advanced settings and deploy. Check each preset after deployment and add the assigned URL to the repository's Website field.

## Reproduce the model

Install the full requirements, then run `python train_model.py`. This overwrites model.json. Put the original [Kaggle training CSV](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification) in data/train.csv or allow KaggleHub to download it. Restart the app after changing the weights.

The project notebook selected C=10 with five-fold cross-validation. The script evaluates that configuration using a stratified 80/20 split and seed 42. The original run classified 392 of 400 correctly. The published estimator is refit on all 2,000 labeled rows, so that score describes the held-out evaluation before refitting. model.json stores the feature order, scaling parameters, class coefficients, intercepts and training ranges. The app computes the three engineered features, standardizes all 23 values and applies softmax.

The probability scores describe model output for this dataset. They are not calibrated guarantees. The dataset does not provide actual retail prices or support current flagship hardware ranges.

The original course project was created by Abdullah Salem Bin Aqeel and Anas Al-Sulimani at King Abdulaziz University.
