"""Gaussian radial basis function classifier with least-squares outputs."""

from numbers import Integral

import numpy as np

from tlbo import minimize


class GaussianRBFClassifier:
    def __init__(self, n_centers=12, seed=42):
        if not isinstance(n_centers, Integral) or not 1 <= n_centers:
            raise ValueError("The number of RBF centers must be a positive integer.")
        self.n_centers = n_centers
        self.seed = seed

    def fit(self, features, labels, *, tlbo_iterations=None, tlbo_population=10, progress=None):
        features = np.asarray(features, dtype=float)
        labels = np.asarray(labels)
        if features.ndim != 2 or features.shape[1] == 0 or not np.isfinite(features).all():
            raise ValueError("Expected a two-dimensional matrix of finite features.")
        if labels.ndim != 1 or len(features) != len(labels):
            raise ValueError("Expected one class label per feature row.")
        classes, class_ids = np.unique(labels, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("RBF classification requires at least two classes.")
        if self.n_centers > len(features):
            raise ValueError(f"The number of RBF centers cannot exceed {len(features)} training rows.")

        rng = np.random.default_rng(self.seed)
        centers = features[rng.choice(len(features), self.n_centers, replace=False)]
        centered = features - features.mean(axis=0)
        spread = np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
        widths = np.full(self.n_centers, spread if spread > 0 else 1.0)
        del centered
        targets = np.eye(len(classes))[class_ids]
        history = None
        if tlbo_iterations is not None:
            centers, widths, history = self._optimize_kernels(
                features, targets, centers, widths, tlbo_population, tlbo_iterations, rng, progress
            )
        weights, _ = self._least_squares(features, targets, centers, widths)

        self.classes_ = classes
        self.centers_ = centers
        self.widths_ = widths
        self.weights_ = weights[:-1]
        self.bias_ = weights[-1]
        self.tlbo_loss_history_ = history
        return self

    def _optimize_kernels(self, features, targets, centers, widths, population, iterations, rng, progress):
        center_size = centers.size

        def unpack(candidate):
            return candidate[:center_size].reshape(centers.shape), np.exp(candidate[center_size:])

        def training_loss(candidate):
            candidate_centers, candidate_widths = unpack(candidate)
            _, loss = self._least_squares(features, targets, candidate_centers, candidate_widths)
            return loss

        log_widths = np.log(widths)
        initial = np.concatenate((centers.ravel(), log_widths))
        lower = np.concatenate((np.tile(features.min(axis=0), len(centers)), log_widths - np.log(10)))
        upper = np.concatenate((np.tile(features.max(axis=0), len(centers)), log_widths + np.log(10)))
        best, history = minimize(training_loss, initial, lower, upper, population, iterations, rng, progress)
        best_centers, best_widths = unpack(best)
        return best_centers, best_widths, history

    def _least_squares(self, features, targets, centers, widths):
        if len(features) <= 50000:
            design = self._design_matrix(features, centers, widths)
            weights = np.linalg.lstsq(design, targets, rcond=None)[0]
            return weights, np.mean((design @ weights - targets) ** 2)

        # Orthogonal reduction preserves the joint least-squares residual norm.
        # Keep only a small triangular factor between blocks of observations.
        factors = []
        for start in range(0, len(features), 8192):
            block = features[start:start + 8192]
            design = self._design_matrix(block, centers, widths)
            joint = np.column_stack((design, targets[start:start + len(block)]))
            factors.append(np.linalg.qr(joint, mode="r"))
        reduced = np.linalg.qr(np.vstack(factors), mode="r")
        split = len(centers) + 1
        design, responses = reduced[:, :split], reduced[:, split:]
        weights = np.linalg.lstsq(design, responses, rcond=None)[0]
        return weights, np.sum((design @ weights - responses) ** 2) / targets.size

    @staticmethod
    def _design_matrix(features, centers, widths):
        design = np.ones((len(features), len(centers) + 1))
        if len(features) >= 8192:
            from scipy.spatial.distance import cdist
            distances = cdist(features, centers, metric="sqeuclidean")
            distances *= -0.5 / widths ** 2
            np.exp(distances, out=design[:, :-1])
            return design
        for index, (center, width) in enumerate(zip(centers, widths)):
            offsets = (features - center) / width
            design[:, index] = np.exp(-0.5 * np.sum(offsets ** 2, axis=1))
        return design

    def decision_function(self, features):
        if not hasattr(self, "centers_"):
            raise ValueError("Fit the RBF classifier before predicting.")
        features = np.asarray(features, dtype=float)
        if (
            features.ndim != 2
            or features.shape[1] != self.centers_.shape[1]
            or not np.isfinite(features).all()
        ):
            raise ValueError("Prediction features must be finite and match the fitted feature count.")
        design = self._design_matrix(features, self.centers_, self.widths_)
        return design[:, :-1] @ self.weights_ + self.bias_

    def predict(self, features):
        return self.classes_[self.decision_function(features).argmax(axis=1)]
