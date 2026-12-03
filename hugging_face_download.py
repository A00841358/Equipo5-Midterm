"""
hugging_face_download.py
Downloads ParaDetox from Hugging Face and prepares it for classify.py, knn.py and detection.py.

Requires:  pip install datasets
Usage:     python hugging_face_download.py

Dataset: s-nlp/paradetox (English). Each row is a pair: a toxic comment and a neutral
rewrite of it. The dataset has no labels, so we create them:
    toxic comment   -> label 1
    neutral version -> label 0

Files created:
    data/train.csv, data/test.csv              text,label   (classifier)
    data/pairs_train.csv, data/pairs_test.csv  toxic,neutral (word detection)

The split is done by toxic comment, not by row: a toxic comment and all of its neutral
versions always end up on the same side. Otherwise the model would be tested on
sentences it already saw almost word for word during training.
Check the dataset card on Hugging Face for license and details.
"""
import csv
import os
import random

from datasets import load_dataset

DATASET = "s-nlp/paradetox"
TOXIC_COL, NEUTRAL_COL = "en_toxic_comment", "en_neutral_comment"
TEST_FRACTION = 0.2
MAX_TOXIC = None  # e.g. 5000 to use fewer comments (KNN gets slow with many)
SEED = 42


def clean(text):
    return " ".join(text.split())


ds = load_dataset(DATASET)["train"]

# Group the neutral versions under their toxic comment.
groups = {}
for row in ds:
    toxic, neutral = clean(row[TOXIC_COL]), clean(row[NEUTRAL_COL])
    if toxic and neutral and toxic.lower() != neutral.lower():
        groups.setdefault(toxic, []).append(neutral)

# A few sentences appear as toxic in one pair and as neutral in another: they cannot be
# both labels, so they are not used as neutral examples.
toxic_texts = {toxic.lower() for toxic in groups}

toxic_list = sorted(groups)
random.Random(SEED).shuffle(toxic_list)
if MAX_TOXIC:
    toxic_list = toxic_list[:MAX_TOXIC]
test_size = int(len(toxic_list) * TEST_FRACTION)
splits = {"test": toxic_list[:test_size], "train": toxic_list[test_size:]}


# exclude: texts already used in train, so that no test sentence was seen during training
# (different toxic comments sometimes have the exact same neutral rewrite).
def write_split(name, toxic_comments, exclude=frozenset()):
    rows, pairs, seen_neutral = [], [], set()
    for toxic in toxic_comments:
        rows.append((toxic, 1))
        for neutral in groups[toxic]:
            pairs.append((toxic, neutral))
            key = neutral.lower()
            if key not in seen_neutral and key not in toxic_texts and key not in exclude:
                seen_neutral.add(key)
                rows.append((neutral, 0))
    random.Random(SEED).shuffle(rows)

    with open(f"data/{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)
    with open(f"data/pairs_{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["toxic", "neutral"])
        w.writerows(pairs)

    toxic_count = sum(label for _, label in rows)
    print(f"{name}: {len(rows)} comments ({toxic_count} toxic, {len(rows) - toxic_count} neutral), "
          f"{len(pairs)} pairs")
    return {text.lower() for text, _ in rows}


os.makedirs("data", exist_ok=True)
train_texts = write_split("train", splits["train"])
write_split("test", splits["test"], exclude=train_texts)

print("Done: data/train.csv, data/test.csv, data/pairs_train.csv, data/pairs_test.csv")
