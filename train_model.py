"""Rebuild the inference weights from the original Kaggle dataset."""
import json
from pathlib import Path
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent

def main():
    folder = ROOT / "data"
    if not (folder / "train.csv").exists():
        import kagglehub
        folder = Path(kagglehub.dataset_download("iabhishekofficial/mobile-price-classification"))
    x = pd.read_csv(folder / "train.csv")
    y = x.pop("price_range")
    assert x.shape == (2000,20) and not x.isna().any().any()
    raw = x.copy()
    x["Screen_Area"] = x.sc_h * x.sc_w
    x["RAM_per_Core"] = x.ram / x.n_cores
    x["Camera_Total"] = x.fc + x.pc
    xt, xv, yt, yv = train_test_split(x, y, test_size=.2, random_state=42, stratify=y)
    # Hyperparameter selected with GridSearchCV in the project notebook.
    model = make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=3000))
    model.fit(xt, yt)
    pred = model.predict(xv)
    metrics = dict(accuracy=accuracy_score(yv,pred), macro_f1=f1_score(yv,pred,average="macro"),
                   correct=int((yv==pred).sum()), holdout=len(yv))
    print(metrics)
    # Refit a fresh pipeline on every labeled observation for inference.
    final = clone(model).fit(x,y)
    scaler, classifier = final.steps[0][1],final.steps[1][1]
    assert classifier.classes_.tolist() == [0,1,2,3]
    data = dict(columns=list(x), mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                coefficients=classifier.coef_.tolist(), intercept=classifier.intercept_.tolist(),
                metrics=metrics, bounds={c:[float(raw[c].min()),float(raw[c].max())] for c in raw})
    (ROOT / "model.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    return final

if __name__ == "__main__":
    main()
