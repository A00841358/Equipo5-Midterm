# Equipo6-Midterm

## Setup

python3 -m venv venv
source venv/bin/activate       
Windows: venv\Scripts\activate
pip install -r requirements.txt   # only needed to download the dataset

## Get the data and train the model

python3 hugging_face_download.py:
downloads ParaDetox (s-nlp/paradetox) and creates data/train.csv and data/test.csv (text,label: toxic = 1, neutral = 0)
plus data/pairs_train.csv and data/pairs_test.csv (toxic,neutral) for detection.py.
80% train / 20% test, split by toxic comment so no test sentence is seen during training.

python3 main.py --data data/train.csv --retrain:
trains and saves model.json

Important: always run it this way the first time, and again every time the data changes.
- If model.json already exists, `python3 main.py` (without --retrain) just loads it and does not train again,
  so it can silently use a model trained with old data (e.g. the previous tweet_eval dataset).
- The default --data path is data/train_sample.csv, which does not exist, so always pass --data data/train.csv.

After that, `python3 main.py` reuses the saved model.json.

## Evaluate and compare
python3 compare_knn.py     # logistic regression vs. KNN baseline
