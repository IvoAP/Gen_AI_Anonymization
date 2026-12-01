import numpy as np
from scipy.special import softmax
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from torch import from_numpy, manual_seed, nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from torch import inference_mode


SEED = 42
MODELS = ("KNN", "MLP", "GNB", "RF", "LR", "DNN", "ADA")


class StableGaussianNB(GaussianNB):
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # Center the joint log scores before exponentiating; subtracting a
        # rounded log normalizer can lose the entire correction for outliers.
        scores = self.predict_joint_log_proba(np.asarray(X, dtype=np.float64))
        return softmax(scores, axis=1)


class DenseNetwork:
    def __init__(self, classes: int):
        self.classes = classes

    def fit(self, x: np.ndarray, y: np.ndarray):
        manual_seed(SEED)
        self.classes_ = np.arange(self.classes)
        self.network = nn.Sequential(
            nn.Linear(x.shape[1], 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, self.classes),
        )
        optimizer = Adam(self.network.parameters())
        loss = nn.CrossEntropyLoss()
        batches = DataLoader(
            TensorDataset(from_numpy(x), from_numpy(y)), batch_size=1024, shuffle=True
        )
        self.network.train()
        for _ in range(10):
            for features, target in batches:
                optimizer.zero_grad()
                loss(self.network(features), target).backward()
                optimizer.step()
        return self

    @inference_mode()
    def predict(self, x: np.ndarray) -> np.ndarray:
        self.network.eval()
        return self.network(from_numpy(x)).argmax(dim=1).numpy()

    @inference_mode()
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        self.network.eval()
        return self.network(from_numpy(x)).softmax(dim=1).numpy()


def build_model(name: str, classes: int):
    match name:
        case "KNN":
            return KNeighborsClassifier(n_neighbors=5)
        case "MLP":
            return MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, random_state=SEED)
        case "GNB":
            return StableGaussianNB()
        case "RF":
            return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
        case "LR":
            return LogisticRegression(max_iter=500, random_state=SEED)
        case "DNN":
            return DenseNetwork(classes)
        case "ADA":
            return AdaBoostClassifier(random_state=SEED)
        case _:
            raise ValueError(f"Unknown model: {name}")
