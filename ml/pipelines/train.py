"""
FraudShield Financial Corp — ML Pipeline v2.0
Data generation + feature engineering + 4-model training + evaluation
Author  : Mandeep Sharma
Copyright © 2026 Mandeep Sharma. All rights reserved.
"""
import numpy as np, pandas as pd, warnings, json, joblib, pathlib, sqlite3
from datetime   import datetime, timedelta
from sklearn.model_selection  import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing    import StandardScaler, OrdinalEncoder
from sklearn.pipeline         import Pipeline
from sklearn.compose          import ColumnTransformer
from sklearn.impute            import SimpleImputer
from sklearn.ensemble         import (GradientBoostingClassifier,
                                       RandomForestClassifier, IsolationForest)
from sklearn.linear_model     import LogisticRegression
from sklearn.neighbors        import NearestNeighbors
from sklearn.metrics          import (average_precision_score, precision_score,
                                       recall_score, f1_score, roc_auc_score,
                                       confusion_matrix, classification_report,
                                       precision_recall_curve)
warnings.filterwarnings("ignore")
np.random.seed(42)

VERSION   = "2.0.0"
COMPANY   = "FraudShield Financial Corp"
COPYRIGHT = "Copyright © 2026 Mandeep Sharma. All rights reserved."
BASE_DIR  = pathlib.Path(__file__).parent.parent.parent.resolve()

# ─────────────────────────────────────────────────────────────────────────────
# MCC CODES (Merchant Category Codes) — high-risk categories
# ─────────────────────────────────────────────────────────────────────────────
HIGH_RISK_MCC = {"5912","5999","7995","5944","5094","7011","4829","6051","5065"}
MCC_CATEGORIES = {
    "5411":"Grocery",         "5812":"Restaurants",     "5541":"Gas Stations",
    "5311":"Department Store","5912":"Drug Store",       "5999":"Misc Retail",
    "7995":"Gambling",        "5944":"Jewelry",          "4829":"Wire Transfer",
    "6051":"Non-Bank Cash",   "7011":"Hotels",           "5944":"Electronics",
    "5065":"Electronics",     "5094":"Jewelry/Watches",  "5411":"Supermarket",
}
COUNTRIES = ["US","GB","CA","AU","DE","FR","NG","RU","CN","BR","MX","IN","PK","KE","UA"]
HIGH_RISK_COUNTRIES = {"NG","RU","CN","UA","PK","KE"}

def _norm(p):
    a = np.array(p, dtype=float); return a / a.sum()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — GENERATE REFERENCE DATA (customers, merchants, devices)
# ─────────────────────────────────────────────────────────────────────────────
def generate_customers(n=1000, seed=42):
    np.random.seed(seed)
    ids = [f"CUST{str(i).zfill(6)}" for i in range(1, n+1)]
    return pd.DataFrame({
        "id":               ids,
        "age":              np.random.randint(18, 75, n),
        "income_tier":      np.random.choice(["low","medium","high","very_high"], n,
                                              p=_norm([20,40,28,12])),
        "credit_score":     np.random.randint(300, 850, n),
        "account_age_days": np.random.randint(30, 3650, n),
        "country":          np.random.choice(COUNTRIES[:8], n, p=_norm([60,8,8,5,5,4,5,5])),
        "avg_monthly_spend":np.clip(np.abs(np.random.lognormal(6.5, 0.8, n)), 500, 20000),
    })

def generate_merchants(n=500, seed=42):
    np.random.seed(seed)
    mccs = list(MCC_CATEGORIES.keys())
    selected = np.random.choice(mccs, n)
    risk_hist = np.random.beta(1.5, 15, n)
    risk_hist_fraud = np.random.choice(selected, n)
    return pd.DataFrame({
        "id":                   [f"MER{str(i).zfill(6)}" for i in range(1, n+1)],
        "name":                 [f"Merchant_{i}" for i in range(1, n+1)],
        "category":             [MCC_CATEGORIES.get(m,"Other") for m in selected],
        "mcc_code":             selected,
        "country":              np.random.choice(COUNTRIES, n, p=_norm([65,5,5,4,3,3,3,3,2,2,2,1,1,1,0])),
        "chargeback_rate":      np.random.beta(1.2, 20, n),
        "fraud_rate_historical":risk_hist,
        "risk_tier":            ["critical" if r>0.15 else "high" if r>0.08 else "medium" if r>0.03 else "low"
                                 for r in risk_hist],
        "is_blacklisted":       (risk_hist > 0.22).astype(int),
    })

def generate_devices(customers_df, n_per_customer=2, seed=42):
    np.random.seed(seed)
    rows = []
    for cid in customers_df["id"]:
        n = np.random.choice([1,2,3], p=_norm([50,35,15]))
        for j in range(n):
            rows.append({
                "id":           f"DEV{len(rows)+1:07d}",
                "customer_id":  cid,
                "device_type":  np.random.choice(["mobile","desktop","tablet","POS"],
                                                  p=_norm([55,28,12,5])),
                "os":           np.random.choice(["iOS","Android","Windows","macOS","Linux"],
                                                  p=_norm([35,30,20,12,3])),
                "fingerprint":  f"FP_{len(rows)+1:08x}",
                "ip_country":   np.random.choice(COUNTRIES[:8], p=_norm([70,5,5,5,4,4,4,3])),
                "is_trusted":   1 if j == 0 else np.random.choice([0,1], p=_norm([40,60])),
            })
    return pd.DataFrame(rows)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — GENERATE TRANSACTIONS WITH REALISTIC PATTERNS
# ─────────────────────────────────────────────────────────────────────────────
def generate_transactions(customers_df, merchants_df, devices_df,
                           n=100000, fraud_rate=0.018, seed=42):
    np.random.seed(seed)
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    custs   = customers_df["id"].tolist()
    merch   = merchants_df["id"].tolist()
    hi_risk_merch = merchants_df[merchants_df["risk_tier"].isin(["high","critical"])]["id"].tolist()
    lo_risk_merch = merchants_df[merchants_df["risk_tier"] == "low"]["id"].tolist()

    # Customer device map
    dev_map = devices_df.groupby("customer_id")["id"].apply(list).to_dict()
    cust_avg = dict(zip(customers_df["id"], customers_df["avg_monthly_spend"] / 30))

    hour_legit = _norm([2,1,1,1,1,2,4,6,7,7,7,7,7,7,7,7,6,6,5,5,4,4,3,2])
    hour_fraud = _norm([5,9,13,13,9,4,3,3,4,4,4,4,4,4,4,4,4,4,3,2,2,2,2,4])

    base_dt = datetime(2025, 1, 1)

    def make_batch(n_batch, is_fraud):
        rows = []
        for i in range(n_batch):
            cust_id = np.random.choice(custs)
            devs    = dev_map.get(cust_id, ["DEV0000001"])
            u_avg   = cust_avg.get(cust_id, 80)

            if is_fraud:
                amount     = float(np.clip(np.abs(np.random.lognormal(5.0, 1.6)), 10, 25000))
                hour       = int(np.random.choice(24, p=hour_fraud))
                merch_id   = np.random.choice(hi_risk_merch if hi_risk_merch else merch)
                is_intl    = int(np.random.random() < 0.48)
                is_cp      = int(np.random.random() < 0.30)
                is_online  = int(np.random.random() < 0.55)
                dev_id     = np.random.choice(devs) if np.random.random() < 0.35 else f"DEV_NEW_{i}"
                is_new_dev = 1 if "NEW" in dev_id else 0
                txn_1hr    = int(np.clip(np.random.poisson(6), 2, 20))
                txn_24hr   = int(np.clip(np.random.poisson(14), 3, 40))
                dist       = float(np.clip(np.random.exponential(700), 50, 18000))
                failed     = int(np.random.choice([0,1,2,3], p=_norm([35,25,22,18])))
                days_card  = int(np.random.randint(0, 150))
                new_ctry   = int(np.random.random() < 0.55)
                m_risk     = float(np.random.beta(5, 2.5))
                hi_mcc     = int(np.random.random() < 0.70)
                d_last     = float(np.clip(np.random.exponential(0.4), 0, 8))
                amt_ratio  = float(amount / max(u_avg, 1))
            else:
                amount     = float(np.clip(np.abs(np.random.lognormal(3.8, 1.2)), 1, 6000))
                hour       = int(np.random.choice(24, p=hour_legit))
                merch_id   = np.random.choice(lo_risk_merch if lo_risk_merch else merch)
                is_intl    = int(np.random.random() < 0.07)
                is_cp      = int(np.random.random() < 0.72)
                is_online  = int(np.random.random() < 0.22)
                dev_id     = np.random.choice(devs)
                is_new_dev = int(np.random.random() < 0.04)
                txn_1hr    = int(np.clip(np.random.poisson(1.8), 1, 8))
                txn_24hr   = int(np.clip(np.random.poisson(4.5), 1, 18))
                dist       = float(np.clip(np.random.exponential(14), 0, 200))
                failed     = int(np.random.choice([0,1,2], p=_norm([94,4,2])))
                days_card  = int(np.random.randint(30, 2500))
                new_ctry   = int(np.random.random() < 0.03)
                m_risk     = float(np.random.beta(1.5, 8))
                hi_mcc     = int(np.random.random() < 0.07)
                d_last     = float(np.clip(np.random.exponential(1.6), 0, 60))
                amt_ratio  = float(amount / max(u_avg * np.random.uniform(0.5, 2.0), 1))

            # User behavioral baseline (independent, realistic noise)
            u_std       = float(u_avg * np.random.uniform(0.3, 0.8))
            amt_zscore  = float((amount - u_avg) / max(u_std, 1))
            amt_24hr    = float(txn_24hr * u_avg * np.random.uniform(0.6, 1.8))
            amt_1hr     = float(txn_1hr  * u_avg * np.random.uniform(0.5, 1.5))
            uniq_merch  = int(min(txn_24hr, max(1, np.random.randint(1, 8))))
            day_offset  = int(np.random.randint(0, 365))
            ts          = base_dt + timedelta(days=day_offset, hours=hour,
                                              minutes=int(np.random.randint(0,60)))
            dow         = ts.weekday()
            is_night    = int(1 <= hour <= 5)
            is_weekend  = int(dow >= 5)
            m_row       = merchants_df[merchants_df["id"]==merch_id]
            hi_ctry     = int(is_intl and (m_row["country"].values[0] if len(m_row) else "US") in HIGH_RISK_COUNTRIES)

            rows.append({
                "id":                     f"TXN{np.random.randint(100000000,999999999)}",
                "customer_id":            cust_id,
                "merchant_id":            merch_id,
                "device_id":              dev_id,
                "amount":                 round(amount, 2),
                "currency":               "USD",
                "transaction_type":       np.random.choice(["purchase","atm","online","contactless","pos"],
                                                            p=_norm([30,10,28,22,10])),
                "card_type":              np.random.choice(["credit","debit","prepaid"],
                                                            p=_norm([55,38,7])),
                "card_present":           is_cp,
                "is_international":       is_intl,
                "is_online":              is_online,
                "merchant_country":       m_row["country"].values[0] if len(m_row) else "US",
                "distance_from_home_km":  round(dist * np.random.uniform(0.8, 1.2), 1),
                "distance_from_last_km":  round(dist, 1),
                "timestamp":              ts.isoformat(),
                "hour_of_day":            hour,
                "day_of_week":            dow,
                "is_night":               is_night,
                "is_weekend":             is_weekend,
                "txn_count_1min":         int(np.random.choice([0,1,2,3], p=_norm([60,25,10,5]))),
                "txn_count_5min":         int(np.random.choice([0,1,2,3,4], p=_norm([45,28,15,8,4]))),
                "txn_count_1hr":          txn_1hr,
                "txn_count_24hr":         txn_24hr,
                "txn_amount_1hr":         round(amt_1hr, 2),
                "txn_amount_24hr":        round(amt_24hr, 2),
                "unique_merchants_24hr":  uniq_merch,
                "user_avg_amount":        round(u_avg, 2),
                "user_std_amount":        round(u_std, 2),
                "amt_vs_user_avg":        round(amt_ratio, 4),
                "amt_zscore":             round(amt_zscore, 4),
                "days_since_last_txn":    round(d_last, 3),
                "merchant_familiarity":   int(not is_new_dev),
                "is_new_device":          is_new_dev,
                "is_new_country":         new_ctry,
                "failed_attempts_24hr":   failed,
                "days_since_card_issued": days_card,
                "merchant_risk_score":    round(m_risk, 4),
                "is_high_risk_mcc":       hi_mcc,
                "is_high_risk_country":   hi_ctry,
                "is_fraud":               int(is_fraud),
            })
        return rows

    print(f"  Generating {n_legit:,} legitimate transactions...")
    legit_rows = make_batch(n_legit, False)
    print(f"  Generating {n_fraud:,} fraudulent transactions...")
    fraud_rows = make_batch(n_fraud, True)

    df = pd.DataFrame(legit_rows + fraud_rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    # Deduplicate IDs
    df["id"] = [f"TXN{str(i).zfill(10)}" for i in range(1, len(df)+1)]
    return df

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — FEATURE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
NUM_FEATURES = [
    "amount","log_amount","user_avg_amount","user_std_amount",
    "amt_vs_user_avg","amt_zscore","log_amt_24hr",
    "txn_count_1min","txn_count_5min","txn_count_1hr","txn_count_24hr",
    "txn_amount_1hr","txn_amount_24hr","unique_merchants_24hr",
    "distance_from_home_km","distance_from_last_km",
    "failed_attempts_24hr","days_since_card_issued",
    "merchant_risk_score","days_since_last_txn",
    "hour_of_day","day_of_week",
    "is_online","is_international","card_present",
    "is_new_device","is_new_country","is_high_risk_mcc","is_high_risk_country",
    "merchant_familiarity","is_night","is_weekend",
]
CAT_FEATURES = ["transaction_type","card_type"]

def add_engineered_features(df):
    df = df.copy()
    df["log_amount"]   = np.log1p(df["amount"])
    df["log_amt_24hr"] = np.log1p(df["txn_amount_24hr"])
    return df

def build_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
        ]), NUM_FEATURES),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), CAT_FEATURES),
    ])

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — SMOTE
# ─────────────────────────────────────────────────────────────────────────────
def apply_smote(X_min, n_samples, k=5, seed=42):
    rng = np.random.RandomState(seed)
    nn  = NearestNeighbors(n_neighbors=k+1, algorithm="ball_tree").fit(X_min)
    _, indices = nn.kneighbors(X_min)
    synthetic = []
    for _ in range(n_samples):
        idx = rng.randint(len(X_min))
        nn_idx = indices[idx, rng.randint(1, k+1)]
        gap    = rng.random(X_min.shape[1])
        synthetic.append(X_min[idx] + gap * (X_min[nn_idx] - X_min[idx]))
    return np.array(synthetic)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — TRAIN & EVALUATE ALL MODELS
# ─────────────────────────────────────────────────────────────────────────────
def train_all_models(df):
    df_eng = add_engineered_features(df)
    X = df_eng[NUM_FEATURES + CAT_FEATURES]
    y = df_eng["is_fraud"].astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)

    print(f"\n  Train: {len(X_tr):,} | Test: {len(X_te):,}")
    print(f"  Fraud in train: {y_tr.sum():,} ({y_tr.mean()*100:.2f}%)")

    pre = build_preprocessor()
    X_tr_p = pre.fit_transform(X_tr)
    X_te_p = pre.transform(X_te)

    # SMOTE
    X_maj = X_tr_p[y_tr==0]; X_min = X_tr_p[y_tr==1]
    n_syn = len(X_maj) - len(X_min)
    print(f"  SMOTE: +{n_syn:,} synthetic fraud samples...")
    X_syn = apply_smote(X_min, n_syn, k=5, seed=42)
    X_bal = np.vstack([X_maj, X_min, X_syn])
    y_bal = np.hstack([np.zeros(len(X_maj)), np.ones(len(X_min)+n_syn)])
    idx   = np.random.permutation(len(X_bal))
    X_bal, y_bal = X_bal[idx], y_bal[idx]
    print(f"  Balanced: {len(X_bal):,} samples")

    # ── Supervised models ────────────────────────────────────
    supervised = {
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.06, max_depth=5,
            subsample=0.85, min_samples_leaf=20, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=0.3, class_weight="balanced", random_state=42),
    }

    results = {}
    print("\n  === Supervised Models ===")
    for name, clf in supervised.items():
        clf.fit(X_bal, y_bal)
        y_prob = clf.predict_proba(X_te_p)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)
        ap  = average_precision_score(y_te, y_prob)
        auc = roc_auc_score(y_te, y_prob)
        f1  = f1_score(y_te, y_pred, zero_division=0)
        prec= precision_score(y_te, y_pred, zero_division=0)
        rec = recall_score(y_te, y_pred, zero_division=0)
        cm  = confusion_matrix(y_te, y_pred)
        results[name] = dict(clf=clf, ap=ap, auc=auc, f1=f1,
                              prec=prec, rec=rec, cm=cm, y_prob=y_prob)
        print(f"  {name:<26} PR-AUC={ap:.4f}  ROC-AUC={auc:.4f}  "
              f"F1={f1:.4f}  FP={cm[0,1]}  FN={cm[1,0]}")

    # ── Isolation Forest (unsupervised anomaly) ──────────────
    print("\n  === Isolation Forest (unsupervised) ===")
    iso = IsolationForest(n_estimators=200, contamination=0.018,
                          random_state=42, n_jobs=-1)
    iso.fit(X_tr_p)
    iso_scores = -iso.score_samples(X_te_p)  # higher = more anomalous
    # Normalise to [0,1]
    iso_min, iso_max = iso_scores.min(), iso_scores.max()
    iso_prob = (iso_scores - iso_min) / max(iso_max - iso_min, 1e-9)
    iso_pred = (iso_prob >= 0.50).astype(int)
    iso_ap   = average_precision_score(y_te, iso_prob)
    iso_auc  = roc_auc_score(y_te, iso_prob)
    iso_f1   = f1_score(y_te, iso_pred, zero_division=0)
    iso_cm   = confusion_matrix(y_te, iso_pred)
    results["Isolation Forest"] = dict(clf=iso, ap=iso_ap, auc=iso_auc,
                                        f1=iso_f1, prec=0, rec=0,
                                        cm=iso_cm, y_prob=iso_prob,
                                        is_unsupervised=True)
    print(f"  {'Isolation Forest':<26} PR-AUC={iso_ap:.4f}  ROC-AUC={iso_auc:.4f}  F1={iso_f1:.4f}")

    # ── Pick best supervised model ────────────────────────────
    best_name = max(
        {k:v for k,v in results.items() if k!="Isolation Forest"},
        key=lambda k: results[k]["ap"]
    )
    best_res = results[best_name]

    # Optimal threshold
    prec_c, rec_c, thresholds = precision_recall_curve(y_te, best_res["y_prob"])
    f1_arr = 2*prec_c*rec_c / np.maximum(prec_c+rec_c, 1e-9)
    best_t = float(thresholds[np.argmax(f1_arr[:-1])])
    y_opt  = (best_res["y_prob"] >= best_t).astype(int)
    cm_opt = confusion_matrix(y_te, y_opt)

    print(f"\n  ★ Best: {best_name}")
    print(f"  Optimal threshold: {best_t:.3f}")
    print(f"  At threshold: Prec={precision_score(y_te,y_opt):.4f}  "
          f"Rec={recall_score(y_te,y_opt):.4f}  F1={f1_score(y_te,y_opt):.4f}")
    print(f"  FP={cm_opt[0,1]}  FN={cm_opt[1,0]}")
    print("\n" + classification_report(y_te, y_opt,
          target_names=["Legitimate","Fraud"], digits=4))

    # ── Feature importance ────────────────────────────────────
    feature_names = NUM_FEATURES + CAT_FEATURES
    clf_best = best_res["clf"]
    if hasattr(clf_best, "feature_importances_"):
        importances = clf_best.feature_importances_
    else:
        importances = np.abs(clf_best.coef_[0]) if hasattr(clf_best, "coef_") else np.zeros(len(feature_names))
    feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)

    return results, best_name, best_t, pre, feat_imp, y_te, best_res

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — SAVE TO DATABASE + MODEL FILES
# ─────────────────────────────────────────────────────────────────────────────
def init_database(db_path):
    schema = (BASE_DIR / "database" / "schema.sql").read_text()
    conn = sqlite3.connect(db_path)
    conn.executescript(schema)

    # Seed tenants
    conn.execute("""INSERT OR IGNORE INTO tenants(id,name,api_key_hash,plan)
                    VALUES('bank_alpha','Alpha National Bank','$2b$12$alpha_hash_here','premium')""")
    conn.execute("""INSERT OR IGNORE INTO tenants(id,name,api_key_hash,plan)
                    VALUES('bank_beta','Beta Credit Union','$2b$12$beta_hash_here','standard')""")
    conn.execute("""INSERT OR IGNORE INTO tenants(id,name,api_key_hash,plan)
                    VALUES('demo','Demo Bank','$2b$12$demo_hash_here','enterprise')""")

    # Seed users (passwords are hashed — plain: admin123, analyst123, viewer123)
    import hashlib
    users = [
        ("bank_alpha","admin@fraudshield.ai","admin123","admin","Mandeep Sharma"),
        ("bank_alpha","analyst@bank.com","analyst123","analyst","Alex Johnson"),
        ("demo","viewer@demo.com","viewer123","viewer","Demo User"),
    ]
    for tenant, email, pwd, role, name in users:
        h = hashlib.sha256(pwd.encode()).hexdigest()
        conn.execute("""INSERT OR IGNORE INTO users(tenant_id,email,password_hash,role,full_name)
                        VALUES(?,?,?,?,?)""", (tenant, email, h, role, name))
    conn.commit()
    return conn

def save_transactions_to_db(conn, txns_df, customers_df, merchants_df, tenant_id="demo"):
    # Save customers
    for _, r in customers_df.iterrows():
        conn.execute("""INSERT OR IGNORE INTO customers
            (id,tenant_id,age,income_tier,credit_score,account_age_days,country,avg_monthly_spend)
            VALUES(?,?,?,?,?,?,?,?)""",
            (r["id"],tenant_id,int(r["age"]),r["income_tier"],int(r["credit_score"]),
             int(r["account_age_days"]),r["country"],float(r["avg_monthly_spend"])))

    # Save merchants
    for _, r in merchants_df.iterrows():
        conn.execute("""INSERT OR IGNORE INTO merchants
            (id,tenant_id,name,category,mcc_code,country,chargeback_rate,fraud_rate_historical,risk_tier,is_blacklisted)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (r["id"],tenant_id,r["name"],r["category"],r["mcc_code"],r["country"],
             float(r["chargeback_rate"]),float(r["fraud_rate_historical"]),r["risk_tier"],int(r["is_blacklisted"])))

    # Save a sample of transactions (10K for demo speed)
    sample = txns_df.sample(min(10000, len(txns_df)), random_state=42)
    for _, r in sample.iterrows():
        try:
            conn.execute("""INSERT OR IGNORE INTO transactions
                (id,tenant_id,customer_id,merchant_id,amount,currency,transaction_type,
                 card_type,card_present,is_international,is_online,
                 distance_from_home_km,distance_from_last_km,timestamp,hour_of_day,day_of_week,
                 is_night,is_weekend,txn_count_1min,txn_count_5min,txn_count_1hr,txn_count_24hr,
                 txn_amount_1hr,txn_amount_24hr,unique_merchants_24hr,user_avg_amount,
                 user_std_amount,amt_vs_user_avg,amt_zscore,days_since_last_txn,
                 merchant_familiarity,is_new_device,is_new_country,failed_attempts_24hr,
                 days_since_card_issued,merchant_risk_score,is_high_risk_mcc,is_high_risk_country,
                 is_fraud)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (str(r["id"]),"demo",str(r["customer_id"]),str(r["merchant_id"]),
                 float(r["amount"]),"USD",str(r["transaction_type"]),str(r["card_type"]),
                 int(r["card_present"]),int(r["is_international"]),int(r["is_online"]),
                 float(r["distance_from_home_km"]),float(r["distance_from_last_km"]),
                 str(r["timestamp"]),int(r["hour_of_day"]),int(r["day_of_week"]),
                 int(r["is_night"]),int(r["is_weekend"]),
                 int(r["txn_count_1min"]),int(r["txn_count_5min"]),int(r["txn_count_1hr"]),int(r["txn_count_24hr"]),
                 float(r["txn_amount_1hr"]),float(r["txn_amount_24hr"]),int(r["unique_merchants_24hr"]),
                 float(r["user_avg_amount"]),float(r["user_std_amount"]),float(r["amt_vs_user_avg"]),
                 float(r["amt_zscore"]),float(r["days_since_last_txn"]),
                 int(r["merchant_familiarity"]),int(r["is_new_device"]),int(r["is_new_country"]),
                 int(r["failed_attempts_24hr"]),int(r["days_since_card_issued"]),
                 float(r["merchant_risk_score"]),int(r["is_high_risk_mcc"]),int(r["is_high_risk_country"]),
                 int(r["is_fraud"])))
        except Exception: pass

    conn.commit()
    print(f"  Saved {len(sample):,} transactions to database")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n{'='*65}")
    print(f"  {COMPANY}")
    print(f"  Fraud Detection ML Pipeline v{VERSION}")
    print(f"  {COPYRIGHT}")
    print(f"{'='*65}\n")

    DATA_DIR  = BASE_DIR / "ml" / "data"  # fraudshield_v2/ml/data
    MODEL_DIR = BASE_DIR / "ml" / "models"  # fraudshield_v2/ml/models
    DB_PATH   = BASE_DIR / "fraudshield.db"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # [1] Generate reference data
    print("[1/6] Generating reference data...")
    customers = generate_customers(1000)
    merchants = generate_merchants(500)
    devices   = generate_devices(customers)
    print(f"  Customers: {len(customers):,}  Merchants: {len(merchants):,}  Devices: {len(devices):,}")

    # [2] Generate transactions
    print("\n[2/6] Generating transaction dataset...")
    txns = generate_transactions(customers, merchants, devices, n=30000, fraud_rate=0.018)
    print(f"  Total: {len(txns):,}  Fraud: {txns['is_fraud'].sum():,} ({txns['is_fraud'].mean()*100:.2f}%)")

    # Sanity checks
    print("\n  Signal direction checks:")
    for col, direction in [("amount","fraud>legit"),("txn_count_1hr","fraud>legit"),
                            ("distance_from_last_km","fraud>legit"),("is_new_device","fraud>legit")]:
        l_val = txns[txns.is_fraud==0][col].mean()
        f_val = txns[txns.is_fraud==1][col].mean()
        ok    = "✓" if f_val > l_val else "✗"
        print(f"  {ok}  {col:<30} legit={l_val:.3f}  fraud={f_val:.3f}")

    # Save CSVs
    customers.to_csv(DATA_DIR/"customers.csv",  index=False)
    merchants.to_csv(DATA_DIR/"merchants.csv",  index=False)
    devices.to_csv(DATA_DIR/"devices.csv",      index=False)
    txns.to_csv(DATA_DIR/"transactions.csv",    index=False)
    # Note: production uses n=100000
    # Sample for API testing
    fraud_sample   = txns[txns.is_fraud==1].head(50)
    legit_sample   = txns[txns.is_fraud==0].head(150)
    sample         = pd.concat([fraud_sample, legit_sample]).sample(frac=1, random_state=42)
    sample.to_csv(DATA_DIR/"sample_transactions.csv", index=False)
    print(f"\n  Saved CSVs to {DATA_DIR}")

    # [3] Train models
    print("\n[3/6] Training ML models...")
    results, best_name, best_threshold, preprocessor, feat_imp, y_te, best_res = train_all_models(txns)

    # [4] Save models
    print("\n[4/6] Saving model artifacts...")
    clf_best = results[best_name]["clf"]

    # Main model package
    main_pkg = {
        "model":         clf_best,
        "preprocessor":  preprocessor,
        "threshold":     best_threshold,
        "model_name":    best_name,
        "version":       VERSION,
        "num_features":  NUM_FEATURES,
        "cat_features":  CAT_FEATURES,
        "pr_auc":        results[best_name]["ap"],
        "roc_auc":       results[best_name]["auc"],
        "f1":            results[best_name]["f1"],
        "precision":     results[best_name]["prec"],
        "recall":        results[best_name]["rec"],
        "feature_importance": feat_imp[:20],
        "trained_at":    datetime.utcnow().isoformat(),
        "trained_by":    "Mandeep Sharma",
    }
    joblib.dump(main_pkg,  MODEL_DIR/"fraudshield_main.pkl")

    # Isolation Forest (anomaly detection)
    iso_pkg = {
        "model":        results["Isolation Forest"]["clf"],
        "preprocessor": preprocessor,
        "version":      VERSION,
        "pr_auc":       results["Isolation Forest"]["ap"],
    }
    joblib.dump(iso_pkg, MODEL_DIR/"fraudshield_isolation.pkl")

    # Metrics JSON
    metrics = {
        "version": VERSION,
        "trained_at": datetime.utcnow().isoformat(),
        "best_model": best_name,
        "optimal_threshold": best_threshold,
        "models": {
            name: {k:v for k,v in res.items()
                   if k not in ("clf","cm","y_prob","y_pred")}
            for name, res in results.items()
        },
        "feature_importance": feat_imp[:20],
        "training_size": len(txns),
        "fraud_rate": float(txns["is_fraud"].mean()),
    }
    # Remove non-serialisable
    for nm in metrics["models"]:
        for k in list(metrics["models"][nm].keys()):
            v = metrics["models"][nm][k]
            if not isinstance(v, (int, float, str, bool, list, dict, type(None))):
                del metrics["models"][nm][k]

    with open(MODEL_DIR/"model_metrics.json","w") as f:
        json.dump(metrics, f, indent=2, default=str)

    feat_df = pd.DataFrame(feat_imp[:20], columns=["feature","importance"])
    feat_df.to_csv(MODEL_DIR/"feature_importance.csv", index=False)
    print(f"  Models saved to {MODEL_DIR}")

    # [5] Init database
    print("\n[5/6] Initialising database...")
    conn = init_database(str(DB_PATH))
    save_transactions_to_db(conn, txns, customers, merchants)
    conn.close()
    print(f"  Database ready: {DB_PATH}")

    # [6] Summary
    print("\n[6/6] Pipeline complete!")
    print(f"\n{'='*65}")
    print(f"  Best Model:    {best_name}")
    print(f"  PR-AUC:        {results[best_name]['ap']:.4f}")
    print(f"  ROC-AUC:       {results[best_name]['auc']:.4f}")
    print(f"  F1:            {results[best_name]['f1']:.4f}")
    print(f"  Threshold:     {best_threshold:.3f}")
    print(f"  Top Feature:   {feat_imp[0][0]} ({feat_imp[0][1]:.4f})")
    print(f"{'='*65}\n")
