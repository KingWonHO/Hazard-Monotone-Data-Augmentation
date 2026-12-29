# tree model of the warning
import numpy as np
import xgboost as xgb

from core.registry import MODELS


# gradient-boosted decision trees (XGBoost) on the summary features
@MODELS.register('gbdt')
class GBDT:
    # cfg: the model section of the yaml file; names: feature names
    def __init__(self, cfg, names):
        self.cfg = cfg
        self.names = names

    # trees on the windows with a target; windows of a runaway record before the positive lead are left out
    def fit(self, X, y, seed):
        keep = y >= 0
        X, y = X[keep], y[keep]
        weight = np.where(y == 1, float(self.cfg.positive_weight), 1.)
        data = xgb.DMatrix(X, label=y, weight=weight, feature_names=self.names, nthread=1)
        params = dict(self.cfg.params, seed=self.cfg.seed_offset + seed)
        self.booster = xgb.train(params, data, num_boost_round=self.cfg.rounds)
        return dict(rows=int(len(y)), positive=int(y.sum()))

    # warning score of each window: the margin of the booster
    def score(self, X):
        data = xgb.DMatrix(X, feature_names=self.names, nthread=1)
        return self.booster.predict(data, output_margin=True)
