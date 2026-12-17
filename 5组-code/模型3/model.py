"""模型3：手写全连接网络，预测缩放后的日流量增量。"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .features import load_features
from .network import NumpyMLP


def predict_fold(x, y, start, stop, *, previous_column="q_nanping_lag0"):
    dates = pd.date_range(start, stop)
    train = x.index < pd.Timestamp(start)
    previous = x[previous_column]
    scale = np.sqrt(100 + previous)
    # 学习相对昨日的流量变化。输入与目标的标准化器只在训练期拟合。
    x_scaler = StandardScaler().fit(x.loc[train])
    train_inputs = x_scaler.transform(x.loc[train])
    test_inputs = x_scaler.transform(x.loc[dates])
    delta = ((y[train] - previous[train]) / scale[train]).to_numpy()[:, None]
    if not np.isfinite(delta).all():
        raise ValueError("Training flow labels are incomplete")
    y_scaler = StandardScaler().fit(delta)
    model = NumpyMLP(hidden=(24,)).fit(train_inputs, y_scaler.transform(delta)[:, 0])
    increments = y_scaler.inverse_transform(model.predict(test_inputs)[:, None])[:, 0]
    result = np.maximum(0, previous.loc[dates].to_numpy() + increments * scale.loc[dates].to_numpy())
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite prediction in fold starting {start}")
    return pd.Series(result, index=dates, name="prediction")


def predict(data, start, stop):
    features, labels = load_features(data, stop)
    return predict_fold(features, labels, start, stop)
