"""
FraudShield Financial Corp — Production Backend API v2.0
Flask REST API: JWT auth, multi-tenant, rule engine, ML inference,
case management, alerts, feedback loop, audit logging.
Author  : Mandeep Sharma
Copyright © 2026 Mandeep Sharma. All rights reserved.
"""
from flask import Flask, request, jsonify, send_file, g
import pandas as pd, numpy as np, joblib, sqlite3, json, hashlib, os
import pathlib, hmac as _hmac, base64, time
from datetime import datetime, timedelta
from functools import wraps

app = Flask(__name__)

BASE_DIR = pathlib.Path(__file__).parent.parent.resolve()
DB_PATH  = str(BASE_DIR / "fraudshield.db")
SECRET_KEY = os.getenv("SECRET_KEY", "fraudshield-secret-2026-mandeep")
MODEL_VERSION = "2.0.0"
COPYRIGHT = "Copyright © 2026 Mandeep Sharma. All rights reserved."

main_model = None
iso_model  = None

def load_models():
    global main_model, iso_model
    mp = BASE_DIR / "ml" / "models"
    for name, path, var in [("main","fraudshield_main.pkl","main_model"),
                              ("iso", "fraudshield_isolation.pkl","iso_model")]:
        full = mp / path
        if full.exists():
            obj = joblib.load(full)
            if name == "main":
                globals()["main_model"] = obj
                print(f"[FraudShield] Model: {obj['model_name']} PR-AUC={obj['pr_auc']:.4f}")
            else:
                globals()["iso_model"] = obj
                print(f"[FraudShield] Isolation Forest loaded")
        else:
            print(f"[FraudShield] WARNING: {path} not found")

# ── DB ────────────────────────────────────────────────────────────────────────
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(e=None):
    db = g.pop("db", None)
    if db: db.close()

def qry(sql, params=(), one=False, commit=True):
    db = get_db()
    cur = db.execute(sql, params)
    if commit: db.commit()
    return cur.fetchone() if one else cur.fetchall()

def row2d(r): return dict(r) if r else None

# ── JWT ───────────────────────────────────────────────────────────────────────
def _b64(b):   return base64.urlsafe_b64encode(b).rstrip(b"=").decode()
def _b64d(s):
    s += "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s)

def make_token(user_id, tenant_id, role, hours=24):
    h = _b64(json.dumps({"alg":"HS256","typ":"JWT"}).encode())
    p = _b64(json.dumps({"sub":str(user_id),"tenant":tenant_id,
                          "role":role,"exp":time.time()+hours*3600}).encode())
    sig = _b64(_hmac.new(SECRET_KEY.encode(),f"{h}.{p}".encode(),"sha256").digest())
    return f"{h}.{p}.{sig}"

def verify_token(tok):
    try:
        h,p,sig = tok.split(".")
        exp_sig = _b64(_hmac.new(SECRET_KEY.encode(),f"{h}.{p}".encode(),"sha256").digest())
        if not _hmac.compare_digest(sig, exp_sig): return None
        data = json.loads(_b64d(p))
        return None if data.get("exp",0)<time.time() else data
    except: return None

def auth(roles=None):
    def dec(f):
        @wraps(f)
        def wrap(*a,**kw):
            tok = request.headers.get("Authorization","")
            if not tok.startswith("Bearer "): return jsonify({"error":"Auth required"}),401
            d = verify_token(tok[7:])
            if not d: return jsonify({"error":"Invalid token"}),401
            if roles and d.get("role") not in roles: return jsonify({"error":"Forbidden"}),403
            g.user = d; g.tenant = d.get("tenant","demo")
            return f(*a,**kw)
        return wrap
    return dec

# ── CORS ──────────────────────────────────────────────────────────────────────
@app.after_request
def cors(r):
    r.headers["Access-Control-Allow-Origin"]  = "*"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    r.headers["Access-Control-Allow-Methods"] = "GET,POST,PUT,DELETE,OPTIONS"
    return r

@app.before_request
def opts():
    if request.method == "OPTIONS": return jsonify({}), 200

# ── Feature engineering ───────────────────────────────────────────────────────
def engineer(d):
    d = dict(d)
    d["log_amount"]   = float(np.log1p(float(d.get("amount",0) or 0)))
    d["log_amt_24hr"] = float(np.log1p(float(d.get("txn_amount_24hr",0) or 0)))
    return d

# ── Fill defaults ────────────────────────────────────────────────────────────
FEATURE_DEFAULTS = {
    "amount":0,"user_avg_amount":100,"user_std_amount":40,
    "amt_vs_user_avg":1.0,"amt_zscore":0,"txn_count_1min":0,"txn_count_5min":1,
    "txn_count_1hr":1,"txn_count_24hr":3,"txn_amount_1hr":0,"txn_amount_24hr":300,
    "unique_merchants_24hr":2,"distance_from_home_km":10,"distance_from_last_km":10,
    "failed_attempts_24hr":0,"days_since_card_issued":365,"merchant_risk_score":0.1,
    "days_since_last_txn":1.0,"hour_of_day":12,"day_of_week":2,
    "is_online":0,"is_international":0,"card_present":1,
    "is_new_device":0,"is_new_country":0,"is_high_risk_mcc":0,"is_high_risk_country":0,
    "merchant_familiarity":1,"is_night":0,"is_weekend":0,
    "transaction_type":"purchase","card_type":"credit",
    "log_amount":0,"log_amt_24hr":0,
}

def fill_defaults(d):
    out = dict(FEATURE_DEFAULTS)
    out.update({k:v for k,v in d.items() if v is not None})
    out["log_amount"]   = float(np.log1p(float(out.get("amount",0))))
    out["log_amt_24hr"] = float(np.log1p(float(out.get("txn_amount_24hr",0))))
    return out

# ── Hard rules ─────────────────────────────────────────────────────────────────
def hard_rules(d):
    flags = []
    amt    = float(d.get("amount",0) or 0)
    t1hr   = int(  d.get("txn_count_1hr",0) or 0)
    t24hr  = int(  d.get("txn_count_24hr",0) or 0)
    fail   = int(  d.get("failed_attempts_24hr",0) or 0)
    dist   = float(d.get("distance_from_last_km",0) or 0)
    newdev = int(  d.get("is_new_device",0) or 0)
    newctry= int(  d.get("is_new_country",0) or 0)
    online = int(  d.get("is_online",0) or 0)
    dc     = int(  d.get("days_since_card_issued",999) or 999)
    himcc  = int(  d.get("is_high_risk_mcc",0) or 0)
    intl   = int(  d.get("is_international",0) or 0)
    hictry = int(  d.get("is_high_risk_country",0) or 0)
    mrisk  = float(d.get("merchant_risk_score",0) or 0)
    cp     = int(  d.get("card_present",1) or 1)

    if t1hr > 15:  flags.append(f"Rule 1 — Velocity: {t1hr} txns/hr (limit 15)")
    if t24hr > 30: flags.append(f"Rule 2 — Daily velocity: {t24hr} txns/24hr (limit 30)")
    if fail >= 4:  flags.append(f"Rule 3 — Failed auth: {fail} attempts in 24hr")
    if dist > 12000: flags.append(f"Rule 4 — Geographic impossibility: {dist:,.0f}km")
    if dc < 7 and amt > 500: flags.append(f"Rule 5 — New card ({dc}d) high amount ${amt:,.2f}")
    if newdev and newctry and online: flags.append("Rule 6 — Triple threat: new device+country+online")
    if intl and hictry and himcc and amt > 200: flags.append(f"Rule 7 — High-risk combo: intl+country+MCC (${amt:,.2f})")
    if mrisk > 0.92: flags.append(f"Rule 8 — Merchant risk critical: {mrisk:.3f}")
    if not cp and newdev and amt > 1000: flags.append(f"Rule 9 — CNP+new device+${amt:,.2f}")
    return flags

# ── ML score ──────────────────────────────────────────────────────────────────
def ml_score(d):
    if not main_model: return 0.5, 0.5
    try:
        eng  = fill_defaults(d)
        df   = pd.DataFrame([eng])
        X    = df[main_model["num_features"] + main_model["cat_features"]]
        Xp   = main_model["preprocessor"].transform(X)
        prob = float(main_model["model"].predict_proba(Xp)[0,1])
        if iso_model:
            Xp2  = iso_model["preprocessor"].transform(X)
            s    = -float(iso_model["model"].score_samples(Xp2)[0])
            iso  = float(np.clip((s-0.3)/0.4, 0, 1))
        else: iso = prob
        return prob, iso
    except Exception as e:
        print(f"[WARN] score error: {e}"); return 0.5, 0.5

# ── Decision ──────────────────────────────────────────────────────────────────
def decide(prob, flags, iso):
    rule_s    = min(len(flags)*0.25, 1.0)
    combined  = round(min(max(prob*0.65 + rule_s*0.25 + iso*0.10, prob), 1.0), 4)
    thresh    = main_model["threshold"] if main_model else 0.50
    pct       = round(combined*100, 2)

    if flags and prob >= 0.35:   return "BLOCKED",  "CRITICAL", pct
    if flags:                    return "FLAGGED",   "HIGH",     pct
    if combined >= thresh:
        risk = "CRITICAL" if combined >= 0.85 else "HIGH"
        return "BLOCKED", risk, pct
    if combined >= 0.40:         return "REVIEW",    "MEDIUM",   pct
    if combined >= 0.20:         return "REVIEW",    "LOW",      pct
    return "APPROVED", "VERY_LOW", pct

# ── Explain ───────────────────────────────────────────────────────────────────
def explain(d, prob, flags, decision):
    reasons = []
    amt     = float(d.get("amount",0) or 0)
    u_avg   = float(d.get("user_avg_amount", amt) or amt)
    dist    = float(d.get("distance_from_last_km",0) or 0)
    t1hr    = int(  d.get("txn_count_1hr",0) or 0)
    newdev  = int(  d.get("is_new_device",0) or 0)
    newctry = int(  d.get("is_new_country",0) or 0)
    fail    = int(  d.get("failed_attempts_24hr",0) or 0)
    night   = int(  d.get("is_night",0) or 0)
    himcc   = int(  d.get("is_high_risk_mcc",0) or 0)
    mrisk   = float(d.get("merchant_risk_score",0) or 0)

    if u_avg>0 and amt>u_avg*3: reasons.append({"factor":"Unusually high amount",
        "detail":f"${amt:,.2f} is {amt/u_avg:.1f}x avg (${u_avg:,.2f})","weight":"HIGH"})
    if dist>500: reasons.append({"factor":"Geographic anomaly",
        "detail":f"{dist:,.0f}km from last transaction","weight":"HIGH"})
    if newdev: reasons.append({"factor":"New device",
        "detail":"Unrecognized device","weight":"MEDIUM"})
    if newctry: reasons.append({"factor":"New country",
        "detail":"Country not associated with this card","weight":"MEDIUM"})
    if t1hr>=5: reasons.append({"factor":"High velocity",
        "detail":f"{t1hr} transactions in 1 hour","weight":"HIGH"})
    if fail>=2: reasons.append({"factor":"Failed auth attempts",
        "detail":f"{fail} PIN/CVV failures in 24hr","weight":"HIGH"})
    if night: reasons.append({"factor":"Night transaction",
        "detail":"1–5am higher risk window","weight":"LOW"})
    if himcc: reasons.append({"factor":"High-risk merchant category",
        "detail":"Elevated fraud-rate MCC code","weight":"MEDIUM"})
    if mrisk>0.7: reasons.append({"factor":"High-risk merchant",
        "detail":f"Merchant risk score: {mrisk:.2f}","weight":"MEDIUM"})
    if not reasons and decision=="APPROVED": reasons.append({"factor":"Normal profile",
        "detail":"All indicators within expected parameters","weight":"NONE"})
    return reasons[:6]

# ── Audit log ──────────────────────────────────────────────────────────────────
def audit(action, entity_type, entity_id, details=None):
    tenant = getattr(g,"tenant","system")
    uid    = getattr(g,"user",{}).get("sub","0")
    qry("INSERT INTO audit_log(tenant_id,user_id,action,entity_type,entity_id,details,ip_address) VALUES(?,?,?,?,?,?,?)",
        (tenant,uid,action,entity_type,str(entity_id),json.dumps(details or {}),
         request.remote_addr))

# ═══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def home():
    dash = BASE_DIR / "frontend" / "index.html"
    if dash.exists(): return send_file(str(dash))
    return jsonify({
        "name": "FraudShield Financial Corp — Fraud Detection API v2.0",
        "version": MODEL_VERSION, "status": "live",
        "author": "Mandeep Sharma", "copyright": COPYRIGHT,
        "model": main_model["model_name"] if main_model else "not loaded",
        "pr_auc": f"{main_model['pr_auc']:.4f}" if main_model else "N/A",
        "endpoints": {
            "auth":         "POST /auth/login",
            "health":       "GET  /health",
            "detect":       "POST /api/v1/detect",
            "batch":        "POST /api/v1/detect/batch",
            "transactions": "GET  /api/v1/transactions",
            "alerts":       "GET  /api/v1/alerts",
            "cases":        "GET  /api/v1/cases",
            "metrics":      "GET  /api/v1/metrics",
            "simulate":     "POST /api/v1/simulate",
        },
        "github": "github.com/mandeepsharma14",
    })

@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "model": main_model["model_name"] if main_model else "not loaded",
        "pr_auc": f"{main_model['pr_auc']:.4f}" if main_model else "N/A",
        "version": MODEL_VERSION, "copyright": COPYRIGHT,
        "timestamp": datetime.utcnow().isoformat(),
    })

# ── AUTH ──────────────────────────────────────────────────────────────────────
@app.route("/auth/login", methods=["POST"])
def login():
    d     = request.get_json(force=True) or {}
    email = d.get("email","").strip().lower()
    pwd   = d.get("password","")
    if not email or not pwd:
        return jsonify({"error":"Email and password required"}), 400

    pw_hash = hashlib.sha256(pwd.encode()).hexdigest()
    user = row2d(qry("SELECT * FROM users WHERE email=? AND password_hash=? AND is_active=1",
                     (email, pw_hash), one=True))
    if not user:
        return jsonify({"error":"Invalid credentials"}), 401

    qry("UPDATE users SET last_login=? WHERE id=?",
        (datetime.utcnow().isoformat(), user["id"]))

    token = make_token(user["id"], user["tenant_id"], user["role"])
    audit("login", "user", user["id"])
    return jsonify({
        "token": token, "user_id": user["id"],
        "email": email, "role": user["role"],
        "tenant_id": user["tenant_id"],
        "full_name": user.get("full_name",""),
        "expires_in": "24h",
    })

@app.route("/auth/me")
@auth()
def me():
    uid  = g.user["sub"]
    user = row2d(qry("SELECT id,email,role,full_name,tenant_id,created_at,last_login FROM users WHERE id=?",
                     (uid,), one=True))
    return jsonify(user or {})

# ── DETECT (real-time) ────────────────────────────────────────────────────────
@app.route("/api/v1/detect", methods=["POST"])
@auth()
def detect():
    d = request.get_json(force=True) or {}
    if not d.get("amount"): return jsonify({"error":"amount required"}), 400

    flags        = hard_rules(d)
    prob, iso    = ml_score(d)
    decision, risk, score = decide(prob, flags, iso)
    reasons      = explain(d, prob, flags, decision)

    txn_id = d.get("transaction_id") or f"TXN{int(time.time()*1000)}"

    # Persist to DB
    try:
        qry("""INSERT OR IGNORE INTO transactions
            (id,tenant_id,customer_id,merchant_id,amount,transaction_type,card_type,
             card_present,is_international,is_online,distance_from_last_km,timestamp,
             hour_of_day,day_of_week,is_night,is_weekend,txn_count_1hr,txn_count_24hr,
             txn_amount_24hr,unique_merchants_24hr,user_avg_amount,amt_vs_user_avg,
             days_since_last_txn,is_new_device,is_new_country,failed_attempts_24hr,
             days_since_card_issued,merchant_risk_score,is_high_risk_mcc,is_high_risk_country,
             fraud_probability,risk_level,decision,rule_flags,model_version)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (txn_id, g.tenant,
             str(d.get("customer_id","UNKNOWN")), str(d.get("merchant_id","UNKNOWN")),
             float(d.get("amount",0)), str(d.get("transaction_type","purchase")),
             str(d.get("card_type","credit")), int(d.get("card_present",1)),
             int(d.get("is_international",0)), int(d.get("is_online",0)),
             float(d.get("distance_from_last_km",0)),
             datetime.utcnow().isoformat(),
             int(d.get("hour_of_day",12)), int(d.get("day_of_week",0)),
             int(d.get("is_night",0)), int(d.get("is_weekend",0)),
             int(d.get("txn_count_1hr",1)), int(d.get("txn_count_24hr",3)),
             float(d.get("txn_amount_24hr",0)), int(d.get("unique_merchants_24hr",1)),
             float(d.get("user_avg_amount",0)), float(d.get("amt_vs_user_avg",1)),
             float(d.get("days_since_last_txn",1)),
             int(d.get("is_new_device",0)), int(d.get("is_new_country",0)),
             int(d.get("failed_attempts_24hr",0)), int(d.get("days_since_card_issued",365)),
             float(d.get("merchant_risk_score",0)), int(d.get("is_high_risk_mcc",0)),
             int(d.get("is_high_risk_country",0)),
             round(prob*100,2), risk, decision, json.dumps(flags), MODEL_VERSION))

        # Auto-create alert for HIGH/CRITICAL
        if risk in ("HIGH","CRITICAL"):
            qry("""INSERT INTO alerts(tenant_id,transaction_id,alert_type,severity,title,description)
                   VALUES(?,?,?,?,?,?)""",
                (g.tenant, txn_id,
                 "fraud_detected" if decision=="BLOCKED" else "flagged_review",
                 risk.lower(),
                 f"{risk} Fraud Alert — ${float(d.get('amount',0)):,.2f}",
                 f"Transaction {txn_id}: {decision}. Fraud score: {score:.1f}%. {len(flags)} rules triggered."))

        # Auto-create case for BLOCKED
        if decision == "BLOCKED":
            qry("""INSERT INTO cases(tenant_id,transaction_id,customer_id,status,priority)
                   VALUES(?,?,?,?,?)""",
                (g.tenant, txn_id, str(d.get("customer_id","UNKNOWN")),
                 "open", "critical" if risk=="CRITICAL" else "high"))

    except Exception as e:
        print(f"[WARN] DB persist error: {e}")

    audit("detect", "transaction", txn_id, {"decision":decision,"score":score})

    return jsonify({
        "transaction_id":     txn_id,
        "decision":           decision,
        "fraud_probability":  score,
        "raw_ml_probability": round(prob*100, 2),
        "anomaly_score":      round(iso*100, 2),
        "risk_level":         risk,
        "rule_flags":         flags,
        "rules_triggered":    len(flags),
        "explanation":        reasons,
        "recommended_action": {
            "BLOCKED":  "Decline immediately. Alert cardholder via SMS/email.",
            "FLAGGED":  "Hold for manual review. Contact cardholder for verification.",
            "REVIEW":   "Approve with enhanced monitoring. Flag account for review.",
            "APPROVED": "Process normally. No action required.",
        }.get(decision, "Review manually"),
        "model_version":  MODEL_VERSION,
        "processed_at":   datetime.utcnow().isoformat(),
    })

# ── BATCH DETECT ──────────────────────────────────────────────────────────────
@app.route("/api/v1/detect/batch", methods=["POST"])
@auth()
def detect_batch():
    if "file" not in request.files:
        return jsonify({"error":"Send CSV as 'file'"}), 400
    try:
        df = pd.read_csv(request.files["file"])
        results = []
        stats   = {"approved":0,"review":0,"flagged":0,"blocked":0}

        for _, row in df.iterrows():
            rec = row.to_dict()
            flags     = hard_rules(rec)
            prob, iso = ml_score(rec)
            dec, risk, score = decide(prob, flags, iso)
            stats[dec.lower()] = stats.get(dec.lower(),0)+1
            results.append({
                "transaction_id": str(rec.get("id","")),
                "decision":       dec,
                "fraud_prob":     score,
                "risk_level":     risk,
                "rules_triggered":len(flags),
            })

        return jsonify({
            "total": len(results), **stats,
            "fraud_rate_pct": round((stats["blocked"]+stats["flagged"])/max(len(results),1)*100,3),
            "predictions": results,
        })
    except Exception as e:
        return jsonify({"error":str(e)}), 500

# ── TRANSACTIONS ──────────────────────────────────────────────────────────────
@app.route("/api/v1/transactions")
@auth()
def transactions():
    limit     = min(int(request.args.get("limit",50)),500)
    offset    = int(request.args.get("offset",0))
    decision  = request.args.get("decision")
    risk      = request.args.get("risk_level")
    customer  = request.args.get("customer_id")

    where = ["tenant_id=?"]
    params = [g.tenant]
    if decision: where.append("decision=?"); params.append(decision.upper())
    if risk:     where.append("risk_level=?"); params.append(risk.upper())
    if customer: where.append("customer_id=?"); params.append(customer)

    sql = f"SELECT * FROM transactions WHERE {' AND '.join(where)} ORDER BY processed_at DESC LIMIT ? OFFSET ?"
    rows = [row2d(r) for r in qry(sql, params+[limit,offset], commit=False)]
    total= qry(f"SELECT COUNT(*) FROM transactions WHERE {' AND '.join(where)}", params, one=True, commit=False)[0]

    return jsonify({"total":total,"limit":limit,"offset":offset,"transactions":rows})

@app.route("/api/v1/transactions/<txn_id>")
@auth()
def transaction_detail(txn_id):
    row = row2d(qry("SELECT * FROM transactions WHERE id=? AND tenant_id=?",
                    (txn_id, g.tenant), one=True, commit=False))
    if not row: return jsonify({"error":"Not found"}), 404
    return jsonify(row)

# ── ALERTS ────────────────────────────────────────────────────────────────────
@app.route("/api/v1/alerts")
@auth()
def alerts():
    limit    = min(int(request.args.get("limit",50)),200)
    resolved = request.args.get("resolved","false").lower()=="true"
    rows = [row2d(r) for r in qry(
        "SELECT * FROM alerts WHERE tenant_id=? AND is_resolved=? ORDER BY created_at DESC LIMIT ?",
        (g.tenant, int(resolved), limit), commit=False)]
    return jsonify({"total":len(rows),"alerts":rows})

@app.route("/api/v1/alerts/<int:alert_id>/resolve", methods=["POST"])
@auth(roles=["admin","analyst"])
def resolve_alert(alert_id):
    qry("UPDATE alerts SET is_resolved=1,resolved_by=?,resolved_at=? WHERE id=? AND tenant_id=?",
        (g.user["sub"], datetime.utcnow().isoformat(), alert_id, g.tenant))
    audit("resolve_alert","alert",alert_id)
    return jsonify({"success":True})

# ── CASES ──────────────────────────────────────────────────────────────────────
@app.route("/api/v1/cases")
@auth()
def cases():
    status  = request.args.get("status","open")
    limit   = min(int(request.args.get("limit",50)),200)
    rows = [row2d(r) for r in qry(
        "SELECT c.*,t.amount,t.decision,t.fraud_probability FROM cases c "
        "LEFT JOIN transactions t ON c.transaction_id=t.id "
        "WHERE c.tenant_id=? AND c.status=? ORDER BY c.opened_at DESC LIMIT ?",
        (g.tenant, status, limit), commit=False)]
    return jsonify({"total":len(rows),"cases":rows})

@app.route("/api/v1/cases/<int:case_id>/decision", methods=["POST"])
@auth(roles=["admin","analyst"])
def case_decision(case_id):
    d = request.get_json(force=True) or {}
    decision = d.get("decision","")  # confirmed_fraud | false_positive
    notes    = d.get("notes","")

    if decision not in ("confirmed_fraud","false_positive","investigating","closed"):
        return jsonify({"error":"Invalid decision"}), 400

    now = datetime.utcnow().isoformat()
    qry("UPDATE cases SET status=?,decision=?,notes=?,assigned_to=?,updated_at=?,closed_at=? WHERE id=? AND tenant_id=?",
        (decision, decision, notes, g.user["sub"], now,
         now if decision in ("confirmed_fraud","false_positive","closed") else None,
         case_id, g.tenant))

    # Update transaction label
    case = row2d(qry("SELECT * FROM cases WHERE id=?", (case_id,), one=True, commit=False))
    if case and case.get("transaction_id"):
        is_fraud = 1 if decision=="confirmed_fraud" else 0
        is_fp    = 1 if decision=="false_positive"  else 0
        qry("UPDATE transactions SET is_fraud=?,is_false_positive=?,confirmed_by=?,confirmed_at=? WHERE id=?",
            (is_fraud, is_fp, g.user["sub"], now, case["transaction_id"]))

    audit("case_decision","case",case_id,{"decision":decision,"notes":notes})
    return jsonify({"success":True,"decision":decision})

# ── METRICS ───────────────────────────────────────────────────────────────────
@app.route("/api/v1/metrics")
@auth()
def metrics():
    db = get_db()
    t  = g.tenant

    total     = db.execute("SELECT COUNT(*) FROM transactions WHERE tenant_id=?",(t,)).fetchone()[0]
    blocked   = db.execute("SELECT COUNT(*) FROM transactions WHERE tenant_id=? AND decision='BLOCKED'",(t,)).fetchone()[0]
    flagged   = db.execute("SELECT COUNT(*) FROM transactions WHERE tenant_id=? AND decision='FLAGGED'",(t,)).fetchone()[0]
    review    = db.execute("SELECT COUNT(*) FROM transactions WHERE tenant_id=? AND decision='REVIEW'",(t,)).fetchone()[0]
    approved  = db.execute("SELECT COUNT(*) FROM transactions WHERE tenant_id=? AND decision='APPROVED'",(t,)).fetchone()[0]
    open_cases= db.execute("SELECT COUNT(*) FROM cases WHERE tenant_id=? AND status='open'",(t,)).fetchone()[0]
    open_alerts=db.execute("SELECT COUNT(*) FROM alerts WHERE tenant_id=? AND is_resolved=0",(t,)).fetchone()[0]
    conf_fraud= db.execute("SELECT COUNT(*) FROM transactions WHERE tenant_id=? AND is_fraud=1",(t,)).fetchone()[0]
    false_pos = db.execute("SELECT COUNT(*) FROM transactions WHERE tenant_id=? AND is_false_positive=1",(t,)).fetchone()[0]

    # Hourly fraud distribution
    hourly = db.execute(
        "SELECT hour_of_day,COUNT(*) n,AVG(fraud_probability) avg_score "
        "FROM transactions WHERE tenant_id=? AND decision='BLOCKED' "
        "GROUP BY hour_of_day ORDER BY hour_of_day", (t,)).fetchall()

    # Decision breakdown
    by_decision = db.execute(
        "SELECT decision,COUNT(*) n FROM transactions WHERE tenant_id=? GROUP BY decision",(t,)).fetchall()

    return jsonify({
        "total_transactions":   total,
        "blocked":              blocked,
        "flagged":              flagged,
        "review":               review,
        "approved":             approved,
        "fraud_rate_pct":       round((blocked+flagged)/max(total,1)*100,3),
        "open_cases":           open_cases,
        "open_alerts":          open_alerts,
        "confirmed_fraud":      conf_fraud,
        "false_positives":      false_pos,
        "model_name":           main_model["model_name"] if main_model else "N/A",
        "model_pr_auc":         main_model["pr_auc"]     if main_model else 0,
        "model_version":        MODEL_VERSION,
        "hourly_fraud":         [{"hour":r[0],"count":r[1],"avg_score":round(r[2] or 0,2)} for r in hourly],
        "by_decision":          [{"decision":r[0],"count":r[1]} for r in by_decision],
    })

# ── CUSTOMER PROFILE ──────────────────────────────────────────────────────────
@app.route("/api/v1/customers/<customer_id>")
@auth()
def customer_profile(customer_id):
    cust = row2d(qry("SELECT * FROM customers WHERE id=?", (customer_id,), one=True, commit=False))
    if not cust: cust = {"id":customer_id,"note":"Customer not in reference data"}

    txns = [row2d(r) for r in qry(
        "SELECT id,amount,decision,risk_level,fraud_probability,timestamp,transaction_type "
        "FROM transactions WHERE customer_id=? AND tenant_id=? ORDER BY timestamp DESC LIMIT 20",
        (customer_id, g.tenant), commit=False)]

    fraud_count = sum(1 for t in txns if t["decision"] in ("BLOCKED","FLAGGED"))

    return jsonify({
        "customer":          cust,
        "recent_transactions":txns,
        "transaction_count": len(txns),
        "fraud_incidents":   fraud_count,
        "risk_profile":      "HIGH" if fraud_count>2 else "MEDIUM" if fraud_count>0 else "LOW",
    })

# ── SIMULATE ──────────────────────────────────────────────────────────────────
SCENARIOS = {
    "normal": {
        "amount":150.0,"card_type":"credit","transaction_type":"purchase",
        "hour_of_day":14,"day_of_week":2,"is_international":0,"card_present":1,
        "is_online":0,"txn_count_1hr":2,"txn_count_24hr":5,"txn_amount_24hr":450,
        "unique_merchants_24hr":3,"user_avg_amount":120,"amt_vs_user_avg":1.25,
        "failed_attempts_24hr":0,"is_new_device":0,"is_new_country":0,
        "distance_from_last_km":8,"days_since_card_issued":365,
        "merchant_risk_score":0.08,"is_high_risk_mcc":0,"is_high_risk_country":0,
        "merchant_familiarity":1,"is_night":0,"is_weekend":0,"days_since_last_txn":1.5,
        "txn_count_1min":0,"txn_count_5min":1,"txn_amount_1hr":150,
        "distance_from_home_km":5,"user_std_amount":45,"amt_zscore":0.67,
        "log_amount":5.02,"log_amt_24hr":6.11,
    },
    "suspicious": {
        "amount":1850.0,"card_type":"credit","transaction_type":"online",
        "hour_of_day":2,"day_of_week":5,"is_international":1,"card_present":0,
        "is_online":1,"txn_count_1hr":6,"txn_count_24hr":14,"txn_amount_24hr":3200,
        "unique_merchants_24hr":8,"user_avg_amount":120,"amt_vs_user_avg":15.4,
        "failed_attempts_24hr":2,"is_new_device":1,"is_new_country":1,
        "distance_from_last_km":4800,"days_since_card_issued":45,
        "merchant_risk_score":0.72,"is_high_risk_mcc":1,"is_high_risk_country":1,
        "merchant_familiarity":0,"is_night":1,"is_weekend":1,"days_since_last_txn":0.08,
        "txn_count_1min":2,"txn_count_5min":4,"txn_amount_1hr":1850,
        "distance_from_home_km":5100,"user_std_amount":45,"amt_zscore":38.4,
        "log_amount":7.52,"log_amt_24hr":8.07,
    },
    "high_fraud": {
        "amount":4200.0,"card_type":"debit","transaction_type":"atm",
        "hour_of_day":3,"day_of_week":6,"is_international":1,"card_present":0,
        "is_online":1,"txn_count_1hr":12,"txn_count_24hr":28,"txn_amount_24hr":18500,
        "unique_merchants_24hr":14,"user_avg_amount":85,"amt_vs_user_avg":49.4,
        "failed_attempts_24hr":5,"is_new_device":1,"is_new_country":1,
        "distance_from_last_km":9800,"days_since_card_issued":3,
        "merchant_risk_score":0.96,"is_high_risk_mcc":1,"is_high_risk_country":1,
        "merchant_familiarity":0,"is_night":1,"is_weekend":1,"days_since_last_txn":0.02,
        "txn_count_1min":3,"txn_count_5min":8,"txn_amount_1hr":4200,
        "distance_from_home_km":9900,"user_std_amount":30,"amt_zscore":135.8,
        "log_amount":8.34,"log_amt_24hr":9.83,
    },
    "card_testing": {
        "amount":1.00,"card_type":"prepaid","transaction_type":"purchase",
        "hour_of_day":23,"day_of_week":0,"is_international":0,"card_present":0,
        "is_online":1,"txn_count_1hr":18,"txn_count_24hr":35,"txn_amount_24hr":35,
        "unique_merchants_24hr":18,"user_avg_amount":200,"amt_vs_user_avg":0.005,
        "failed_attempts_24hr":6,"is_new_device":1,"is_new_country":0,
        "distance_from_last_km":200,"days_since_card_issued":1,
        "merchant_risk_score":0.55,"is_high_risk_mcc":0,"is_high_risk_country":0,
        "merchant_familiarity":0,"is_night":1,"is_weekend":0,"days_since_last_txn":0.01,
        "txn_count_1min":3,"txn_count_5min":9,"txn_amount_1hr":18,
        "distance_from_home_km":220,"user_std_amount":80,"amt_zscore":-2.49,
        "log_amount":0.69,"log_amt_24hr":3.56,
    },
}

@app.route("/api/v1/simulate", methods=["POST"])
@auth()
def simulate():
    d        = request.get_json(force=True) or {}
    scenario = d.get("scenario","normal")
    if scenario not in SCENARIOS: return jsonify({"error":f"Unknown scenario: {scenario}"}),400

    base = dict(SCENARIOS[scenario])
    base.update({k:v for k,v in d.items() if k != "scenario"})
    base["customer_id"]  = "SIM_CUSTOMER_001"
    base["merchant_id"]  = "SIM_MERCHANT_001"
    base["transaction_id"] = f"SIM_{scenario.upper()}_{int(time.time())}"
    base["is_simulation"] = True

    flags        = hard_rules(base)
    prob, iso    = ml_score(base)
    decision, risk, score = decide(prob, flags, iso)
    reasons      = explain(base, prob, flags, decision)

    return jsonify({
        "scenario":          scenario,
        "transaction":       base,
        "decision":          decision,
        "fraud_probability": score,
        "risk_level":        risk,
        "rule_flags":        flags,
        "explanation":       reasons,
        "model_version":     MODEL_VERSION,
    })

# ── MODEL INFO ────────────────────────────────────────────────────────────────
@app.route("/api/v1/features")
@auth()
def features():
    if not main_model: return jsonify({"error":"Model not loaded"}),503
    imp = main_model.get("feature_importance", [])
    return jsonify({
        "model_name":     main_model["model_name"],
        "version":        MODEL_VERSION,
        "pr_auc":         main_model["pr_auc"],
        "roc_auc":        main_model["roc_auc"],
        "f1":             main_model["f1"],
        "precision":      main_model["precision"],
        "recall":         main_model["recall"],
        "threshold":      main_model["threshold"],
        "num_features":   len(main_model["num_features"]),
        "cat_features":   len(main_model["cat_features"]),
        "feature_importance": [{"feature":f,"importance":round(float(v),6)} for f,v in imp[:15]],
        "hard_rules": 9,
        "training_size": "30,000 transactions (production: 100,000+)",
        "smote_applied": True,
        "trained_at": main_model.get("trained_at",""),
        "trained_by": main_model.get("trained_by","Mandeep Sharma"),
    })

# ── STARTUP ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_models()
    port = int(os.getenv("PORT", 5002))
    print(f"[FraudShield] Starting on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
