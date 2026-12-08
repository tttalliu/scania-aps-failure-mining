import numpy as np
from xgboost import XGBClassifier
class FoldWeightedXGB(XGBClassifier):
    def fit(self, X, y, **kwargs):
        y_arr = np.asarray(y)
        self.set_params(scale_pos_weight=float((y_arr == 0).sum() / (y_arr == 1).sum()))
        return super().fit(X, y, **kwargs)