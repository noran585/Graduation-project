import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error

def train_all_models(train_df, val_df, test_df):

    # Feature sets
    xgb_features = [
        'stoch_%K', 'COIN50_ewm_5', 'rolling_min', 'rolling_max', 'COIN50_vol_10',
        'COIN50_ewm_10', 'ATR', 'COIN50_return_lag_14', 'stoch_%D', 'COIN50_ma_10'
    ]

    lgb_features = [
        'stoch_%K', 'COIN50_return_lag_3', 'weekend', 'COIN50_ma_5', 'MACD', 'COIN50_vol_3',
        'COIN50_ma_3', 'COIN50_ewm_3', 'ATR', 'COIN50_return_lag_7', 'COIN50_mom_2',
        'stoch_%D', 'COIN50_ewm_5', 'COIN50_vol_10', 'sin_day'
    ]

    cat_features = [
        'stoch_%K', 'stoch_%D', 'ATR', 'COIN50_ewm_5', 'COIN50_ma_5', 'COIN50_ma_3',
        'COIN50_vol_10', 'COIN50_vol_3', 'COIN50_ewm_3', 'MACD', 'COIN50_return_lag_14',
        'weekend', 'COIN50_mom_2', 'COIN50_return_lag_3'
    ]

    models = {}

    # XGBoost
    xgb_model = xgb.XGBRegressor(
        n_estimators=80,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=5,
        random_state=42
    )
    xgb_model.fit(train_df[xgb_features], train_df['COIN50_return'],
                  eval_set=[(val_df[xgb_features], val_df['COIN50_return'])],
                  early_stopping_rounds=50,
                  verbose=False)
    xgb_pred = xgb_model.predict(test_df[xgb_features])
    xgb_rmse = mean_squared_error(test_df['COIN50_return'], xgb_pred, squared=False)
    models['xgb'] = (xgb_model, xgb_rmse)

    # LightGBM
    lgb_model = lgb.LGBMRegressor(
        n_estimators=3000,
        learning_rate=0.006,
        max_depth=7,
        num_leaves=40,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.4,
        reg_lambda=0.4,
        random_state=42
    )
    lgb_model.fit(train_df[lgb_features], train_df['COIN50_return'],
                  eval_set=[(val_df[lgb_features], val_df['COIN50_return'])],
                  early_stopping_rounds=200,
                  verbose=False)
    lgb_pred = lgb_model.predict(test_df[lgb_features])
    lgb_rmse = mean_squared_error(test_df['COIN50_return'], lgb_pred, squared=False)
    models['lgb'] = (lgb_model, lgb_rmse)

    # CatBoost
    cat_model = CatBoostRegressor(
        iterations=2500,
        learning_rate=0.0055,
        depth=6,
        l2_leaf_reg=14.0,
        subsample=0.95,
        colsample_bylevel=0.8,
        random_seed=42,
        early_stopping_rounds=200,
        verbose=0
    )
    cat_model.fit(train_df[cat_features], train_df['COIN50_return'],
                  eval_set=(val_df[cat_features], val_df['COIN50_return']))
    cat_pred = cat_model.predict(test_df[cat_features])
    cat_rmse = mean_squared_error(test_df['COIN50_return'], cat_pred, squared=False)
    models['cat'] = (cat_model, cat_rmse)

    return models
