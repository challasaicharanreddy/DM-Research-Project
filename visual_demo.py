"""Serve the paper's classification experiments locally and stream freshly fitted results."""
import json
import os
from threading import Lock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import diabetes_roc, fit_models, impute
from benchmark_data import PCA_COMPONENTS, SOURCES, fetch_files, load_dataset
from prepare_data import Preprocessor, stratified_split

RUN_LOCK = Lock()
ROOT = Path(__file__).resolve().parent
SETTINGS = SimpleNamespace(seed=42, centers=12, population=10, iterations=20)
NAMES = {"rbf": "Plain RBF", "rbf_tlbo": "RBF + TLBO", "logistic": "Logistic regression",
         "decision_tree": "Decision tree"}


def experiment(dataset, mode, emit):
    emit("status", "Loading " + dataset + " observations")
    files = fetch_files(dataset, ROOT / "benchmark-data", False)
    x, y, official = load_dataset(dataset, files)
    if dataset == "forest":
        groups = [x[:, 10:14], x[:, 14:54]]
        if any(not np.all(group.sum(axis=1) == 1) for group in groups):
            raise ValueError("Invalid wilderness or soil indicator group.")
        x = np.column_stack([x[:, :10], *(group.argmax(axis=1) + 1 for group in groups)])
    if mode == "roc":
        emit("status", "Fitting three classifiers on each of ten stratified folds (IQR capping, no PCA)")
        emit("roc", diabetes_roc(x, y, SETTINGS))
        return
    if official is None:
        train, test = stratified_split(y, .2, SETTINGS.seed)
    else:
        train, test = np.arange(official), np.arange(official, len(y))
    emit("status", f"Split {len(y):,} rows into {len(train):,} training and {len(test):,} held-out rows.")
    training, testing = impute(x[train], x[test])
    components = PCA_COMPONENTS[dataset] if mode == "pca" else None
    processor = Preprocessor(True, components).fit(training)
    mask = processor.outlier_mask(training)
    row, col = np.unravel_index(np.argmax(mask), mask.shape)
    emit("status", f"IQR capping affected {mask.sum():,} training values across {mask.any(axis=1).sum():,} rows.")
    if mask[row, col]:
        value = training[row,col]
        lo, hi = processor.lower_[col], processor.upper_[col]
        emit("status", f"Training row {row+1}, feature {col+1}: {value:g} → {np.clip(value,lo,hi):g} (bounds {lo:g} to {hi:g}).")
    training, testing = processor.transform(training), processor.transform(testing)
    emit("status", f"{x.shape[1]} input features → {training.shape[1]} model inputs. Fitting classifiers.")
    def report_iteration(iteration, loss):
        emit("status", f"TLBO iteration {iteration}/{SETTINGS.iterations} complete · best training MSE {loss:.6g}")

    for name, model in fit_models(training, y[train], SETTINGS, progress=report_iteration):
        correct = int(np.sum(model.predict(testing) == y[test]))
        emit("score", [NAMES[name], correct, len(test)])
        if name == "rbf":
            emit("status", "Running TLBO teacher and learner updates; refitting output weights for each candidate.")
        if name == "rbf_tlbo":
            history = model.tlbo_loss_history_
            emit("status", f"Best training MSE: {history[0]:.6g} at initialization → {history[-1]:.6g} after 20 iterations.")
            emit("status", "Fitting logistic regression.")
        if name == "logistic":
            emit("status", "Fitting the decision tree.")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write((ROOT / "simulation.html").read_bytes())

    def do_POST(self):
        request = urlsplit(self.path)
        query = parse_qs(request.query)
        dataset = query.get("dataset", [""])[0]
        mode = query.get("mode", [""])[0]
        if request.path != "/run" or dataset not in SOURCES or mode not in ("pca","raw","roc") or (mode == "roc" and dataset != "diabetes"):
            self.send_error(400)
            return
        if not RUN_LOCK.acquire(blocking=False):
            self.send_error(409, "Another experiment is running")
            return
        try:
            self.stream_experiment(dataset, mode)
        finally:
            RUN_LOCK.release()

    def stream_experiment(self, dataset, mode):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def emit(kind, value):
            self.wfile.write((json.dumps([kind, value]) + "\n").encode())
            self.wfile.flush()

        try:
            with threadpool_limits(limits=1):
                experiment(dataset, mode, emit)
            emit("status", "Run complete.")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as error:
            emit("status", f"Run failed: {error}")


if __name__ == "__main__":
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    port = int(os.environ.get("PORT", 8765))
    with ThreadingHTTPServer((host, port), Handler) as server:
        print(f"Live research demo: http://{host}:{port}", flush=True)
        server.serve_forever()
