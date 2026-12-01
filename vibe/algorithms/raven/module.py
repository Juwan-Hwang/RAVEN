"""RAVEN adapter for VIBE (https://github.com/vector-index-bench/vibe).

The build/search protocol here is the exact one used for all RAVEN-vs-rival measurements in the RAVEN development log
(internal evaluation harness): Vamana-style graph (pipg build, r=48, l=200), 4-bit scalar-quantized navigation codes,
f32 re-ranking of rerank_factor*k candidates, build-time plan calibrated for the evaluation k (VIBE @count).

Metrics: euclidean -> L2 on raw vectors. cosine / normalized -> rows L2-normalised (in place, see Memory), L2 search on
the unit sphere (same ranking as cosine); queries are normalised natively in search().
Zero rows stay zero (no NaN). ip is not supported.

OOD datasets: VIBE calls fit_ood(X_train, X_learn, X_learn_neighbors). RAVEN (auto-select) first probes the
graph built without MDB: recall of the learn queries (ground truth = X_learn_neighbors) vs an in-distribution midpoint
reference; only when the learn recall is clearly lower does it add MDB "miss-driven bridge" edges, using
X_learn_neighbors as the ground truth and NL = min(len(learn), 0.1*n) learn queries. The decision depends only on the
data, never on the dataset name.

Query arguments: an entry of the ef grid is an int ef or "<ef>f" / "<ef>s<sd>" / "<ef>o" (query-time modes, the same
grid for every dataset; none of them changes the build or the plan).

Memory: angular metrics normalise the caller's float32 array in place in 64k-row chunks (as the official VIBE
glass adapter does with `X /= norm`) instead of allocating a normalised copy; values are bit-identical to the old path.
"""
import os

import numpy as np

import raven

from ..base.module import BaseANN


class Raven(BaseANN):
    def __init__(self, metric, count, r, l, quantization, rerank_factor, mdb=True):
        if metric not in ("euclidean", "cosine", "normalized"):
            raise NotImplementedError(f"RAVEN does not support metric {metric!r}")
        self.metric = metric
        self.count = int(count)  # VIBE @count = evaluation k; the build-time plan is calibrated for it
        self.r = int(r)
        self.l = int(l)
        self.quantization = quantization
        self.rerank_factor = int(rerank_factor)
        self.mdb = bool(mdb)
        self.ef = None
        self.ood = False
        self.searcher = None

    def _prepare(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        if self.metric in ("cosine", "normalized"):
            # normalise in place, 64k rows at a time (no full-size copy, no full-size X*X temporary), like the
            # official VIBE glass adapter's `X /= norm`. Per-row arithmetic is the same np.linalg.norm + division as the
            # old copying path, so the result is bit-identical; zero rows stay zero (max(.,1e-30)).
            if not X.flags.writeable:
                X = X.copy()
            for s in range(0, len(X), 65536):
                X[s:s + 65536] /= np.maximum(np.linalg.norm(X[s:s + 65536], axis=1, keepdims=True), 1e-30)
        return X

    def _index(self, dim):
        return raven.Index(
            "euclidean",
            dim,
            r=self.r,
            l=self.l,
            quantization=self.quantization,
            rerank_factor=self.rerank_factor,
            k=self.count,
            build_threads=1,  # VIBE: every index is built with a single thread
        )

    def _finish(self, index):
        self.searcher = index.searcher(k=self.count)
        if self.metric in ("cosine", "normalized"):
            self.searcher.set_normalize(True)
        plan = self.searcher.plan()
        self.plan_hash = plan[1] if plan else "none"

    def fit(self, X):
        X = self._prepare(X)
        index = self._index(X.shape[1])
        index.build(X)
        del X
        self._finish(index)
        del index

    def fit_ood(self, X_train, X_learn, X_learn_neighbors):
        if not self.mdb or X_learn is None or len(X_learn) == 0:
            return self.fit(X_train)
        self.ood = True
        X = self._prepare(X_train)
        index = self._index(X.shape[1])
        learn = np.ascontiguousarray(X_learn, dtype=np.float32)
        nb = None if X_learn_neighbors is None else np.ascontiguousarray(X_learn_neighbors, dtype=np.int64)
        if os.environ.get("RAVEN_MDB_EXTGT") == "0":  # override for A/B: ignore X_learn_neighbors (previous behaviour)
            nb = None
        # library defaults for the array path: probe first (MDB only if the learn queries are clearly harder for the
        # graph than in-distribution queries), efl=100 q8=True rounds=1, ground truth = X_learn_neighbors,
        # nl = min(len(learn), 0.1*n); learn rows are unit-normalised in the library for angular metrics
        index.build_ood(X, learn, normalize=self.metric in ("cosine", "normalized"), learn_neighbors=nb)
        self.mdb_info = index.learn_info()
        del X, learn
        self._finish(index)
        del index

    def set_query_arguments(self, ef):
        # an entry is an int ef (unchanged path, bit-identical) or "<ef>f" / "<ef>s<sd>" / "<ef>o" (query-time
        # override, same grid for every dataset): "f" searches the plan's high-ef (full-degree) segment directly at ef,
        # filling the frontier seam between the truncated segment's last point and the full segment's first point;
        # "s<sd>" forces search degree sd on the base path; "o" is the base path with the build-time calibrated
        # wide-rerank (LPRR) cascade switched off. None of them changes the build or the plan.
        s = str(ef)
        i = 0
        while i < len(s) and s[i].isdigit():
            i += 1
        self.ef, self.qmode = int(s[:i]), s[i:]
        self.searcher.set_ef(self.ef)
        if self.qmode or hasattr(self.searcher, "set_query_mode"):
            self.searcher.set_query_mode(self.qmode)

    def query(self, v, n):
        # ids are unique row numbers, at most n of them (fewer when ef < n)
        return self.searcher.search(np.ascontiguousarray(v, dtype=np.float32), n).view(np.int64)[:n]

    def get_additional(self):
        info = getattr(self, "mdb_info", None)
        mdb = "none" if info is None else ("on" if "MDB ON" in info[1] else "off")
        return {"plan_hash": getattr(self, "plan_hash", "none"), "mdb": mdb}

    def __str__(self):
        return "RAVEN(metric=%s, k=%d, r=%d, l=%d, quant=%s, rerank=%d, mdb=%s, ef=%s%s)" % (
            self.metric,
            self.count,
            self.r,
            self.l,
            self.quantization,
            self.rerank_factor,
            "probe" if self.ood else "off",
            self.ef,
            getattr(self, "qmode", ""),
        )
