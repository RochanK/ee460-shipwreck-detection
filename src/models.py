"""All the models that get compared. Each classical one takes the 49 hand made features."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC


def squash(X):
    """Signed log: lengths, areas and SNR have long tails that would dominate the linear models."""
    return np.sign(X) * np.log1p(np.abs(X))


def _scaled(clf):
    return make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(squash), StandardScaler(), clf)


def logistic(C=0.1, weight="balanced"):
    return _scaled(LogisticRegression(C=C, class_weight=weight, max_iter=3000))


def linear_svm(C=0.01, weight="balanced"):
    return _scaled(LinearSVC(C=C, class_weight=weight, max_iter=20000))


def rbf_svm(C=1.0, gamma=0.01, weight="balanced"):
    return _scaled(SVC(C=C, gamma=gamma, class_weight=weight))


def forest(min_leaf=3, weight="balanced"):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(400, min_samples_leaf=min_leaf, class_weight=weight, n_jobs=-1, random_state=0))


def boosted(leaves=16, weight="balanced"):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=leaves, min_samples_leaf=15,
                                          l2_regularization=2.0, class_weight=weight, random_state=0)


# model -> (builder, settings tried in cross validation)
GRID = {
    "Logistic regression": (logistic, [dict(C=c, weight=w) for c in (0.01, 0.1, 1) for w in (None, "balanced")]),
    "Linear SVM": (linear_svm, [dict(C=c, weight=w) for c in (0.001, 0.01, 0.1) for w in (None, "balanced")]),
    "RBF SVM": (rbf_svm, [dict(C=c, gamma=g, weight=w) for c in (1, 10) for g in (0.003, 0.01, 0.03) for w in (None, "balanced")]),
    "Random forest": (forest, [dict(min_leaf=k) for k in (1, 3, 10)]),
    "Boosted trees": (boosted, [dict(leaves=k) for k in (6, 16, 31)]),
}


def scores(model, X):
    """Any score that ranks objects: a probability if the model has one, the margin otherwise."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


class PCAAnomaly:
    """Unsupervised check: learn what ordinary seabed looks like, score a chip by how badly it is rebuilt."""

    def __init__(self, k=30):
        self.pca = PCA(k, random_state=0)

    @staticmethod
    def _flat(chips):
        return chips[:, 0, 16:48, 16:48].reshape(len(chips), -1)  # middle 100 m of the relief channel

    def fit(self, chips, y):
        self.pca.fit(self._flat(chips[y == 0]))
        return self

    def score(self, chips):
        F = self._flat(chips)
        return ((F - self.pca.inverse_transform(self.pca.transform(F))) ** 2).mean(1)


class CNN(nn.Module):
    """Four conv blocks, global average pool, one linear layer. width=16 gives about 80k weights."""

    def __init__(self, width=16, dropout=0.3):
        super().__init__()
        sizes = [4, width, 2 * width, 4 * width, 6 * width]
        self.body = nn.Sequential(*[nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
                                    for a, b in zip(sizes, sizes[1:])])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(sizes[-1], 1))

    def forward(self, x):
        return self.head(self.body(x)).squeeze(1)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def train_cnn(X, y, X_val=None, y_val=None, width=16, epochs=20, augment=True, seed=0):
    """AdamW on weighted cross entropy, fixed one-cycle schedule. If a validation set is given, also returns the
    training and validation PR-AUC after every epoch (only for the overfitting plots, it does not affect training)."""
    from sklearn.metrics import average_precision_score
    torch.manual_seed(seed)
    dev = device()
    net = CNN(width).to(dev)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype("float32"))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * ((len(X) + 127) // 128))
    weight = torch.tensor(float((y == 0).sum() / max((y == 1).sum(), 1)) ** 0.5, device=dev)  # full ratio overshoots
    history = []
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(Xt))
        for i in range(0, len(order), 128):
            b = order[i:i + 128]
            xb, yb = Xt[b].to(dev), yt[b].to(dev)
            if augment:  # a wreck can lie in any direction
                xb = torch.rot90(xb, int(torch.randint(4, (1,))), (2, 3))
                if torch.rand(1) < 0.5:
                    xb = torch.flip(xb, (3,))
            loss = nn.functional.binary_cross_entropy_with_logits(net(xb), yb, pos_weight=weight)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if X_val is not None:
            val = average_precision_score(y_val, predict_cnn(net, X_val, tta=False))
            history.append((epoch + 1, average_precision_score(y, predict_cnn(net, X, tta=False)), val))
    return net, history


@torch.no_grad()
def predict_cnn(net, X, tta=True):
    """Wreck probability. tta averages the four 90 degree rotations."""
    net.eval()
    dev = next(net.parameters()).device
    out = []
    for i in range(0, len(X), 512):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + 512])).to(dev)
        turns = range(4) if tta else range(1)
        out.append(torch.stack([torch.sigmoid(net(torch.rot90(xb, k, (2, 3)))) for k in turns]).mean(0).cpu().numpy())
    return np.concatenate(out)
