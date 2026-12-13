import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import normalize


def tfidf_logreg(train_text, train_y, eval_text, seed):
    features = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)),
    ])
    model = Pipeline([
        ('tfidf', features),
        ('clf', LogisticRegression(C=10.0, max_iter=500, random_state=seed)),
    ])
    model.fit(train_text, train_y)
    return model.predict(eval_text)


def embedding_logreg(train_x, train_y, eval_x, seed):
    model = LogisticRegression(C=10.0, max_iter=500, random_state=seed)
    model.fit(train_x, train_y)
    return model.predict(eval_x)


def nearest_centroid(train_x, train_y, eval_x):
    classes = np.unique(train_y)
    train_x = normalize(train_x)
    centroids = np.stack([train_x[train_y == c].mean(axis=0) for c in classes])
    similarities = normalize(eval_x) @ normalize(centroids).T
    return classes[similarities.argmax(axis=1)]
