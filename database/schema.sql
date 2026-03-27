-- ============================================================
--  FraudShield Financial Corp — Production Database Schema v2.0
--  Author  : Mandeep Sharma
--  Copyright © 2026 Mandeep Sharma. All rights reserved.
--  Compatible with: SQLite (dev) | PostgreSQL (production)
-- ============================================================

CREATE TABLE IF NOT EXISTS tenants (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    api_key_hash TEXT NOT NULL,
    plan TEXT DEFAULT 'standard',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT 1
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT DEFAULT 'analyst',
    full_name TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP,
    is_active BOOLEAN DEFAULT 1,
    FOREIGN KEY(tenant_id) REFERENCES tenants(id)
);

CREATE TABLE IF NOT EXISTS customers (
    id TEXT PRIMARY KEY,
    tenant_id TEXT,
    age INTEGER,
    income_tier TEXT,
    credit_score INTEGER,
    account_age_days INTEGER,
    country TEXT DEFAULT 'US',
    state TEXT,
    avg_monthly_spend REAL DEFAULT 0,
    transaction_count INTEGER DEFAULT 0,
    fraud_count INTEGER DEFAULT 0,
    risk_score REAL DEFAULT 0.0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS merchants (
    id TEXT PRIMARY KEY,
    tenant_id TEXT,
    name TEXT,
    category TEXT,
    mcc_code TEXT,
    country TEXT DEFAULT 'US',
    chargeback_rate REAL DEFAULT 0.0,
    fraud_rate_historical REAL DEFAULT 0.0,
    risk_tier TEXT DEFAULT 'low',
    is_blacklisted BOOLEAN DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS devices (
    id TEXT PRIMARY KEY,
    customer_id TEXT,
    device_type TEXT,
    os TEXT,
    fingerprint TEXT,
    ip_country TEXT,
    is_trusted BOOLEAN DEFAULT 0,
    first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    transaction_count INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS transactions (
    id TEXT PRIMARY KEY,
    tenant_id TEXT,
    customer_id TEXT,
    merchant_id TEXT,
    device_id TEXT,
    amount REAL NOT NULL,
    currency TEXT DEFAULT 'USD',
    transaction_type TEXT,
    card_type TEXT,
    card_present BOOLEAN DEFAULT 1,
    is_international BOOLEAN DEFAULT 0,
    is_online BOOLEAN DEFAULT 0,
    merchant_country TEXT DEFAULT 'US',
    merchant_city TEXT,
    merchant_lat REAL,
    merchant_lng REAL,
    distance_from_home_km REAL DEFAULT 0,
    distance_from_last_km REAL DEFAULT 0,
    timestamp TIMESTAMP NOT NULL,
    hour_of_day INTEGER,
    day_of_week INTEGER,
    is_night BOOLEAN DEFAULT 0,
    is_weekend BOOLEAN DEFAULT 0,
    txn_count_1min INTEGER DEFAULT 0,
    txn_count_5min INTEGER DEFAULT 0,
    txn_count_1hr INTEGER DEFAULT 0,
    txn_count_24hr INTEGER DEFAULT 0,
    txn_amount_1hr REAL DEFAULT 0,
    txn_amount_24hr REAL DEFAULT 0,
    unique_merchants_24hr INTEGER DEFAULT 0,
    user_avg_amount REAL DEFAULT 0,
    user_std_amount REAL DEFAULT 0,
    amt_vs_user_avg REAL DEFAULT 1.0,
    amt_zscore REAL DEFAULT 0,
    days_since_last_txn REAL DEFAULT 0,
    merchant_familiarity BOOLEAN DEFAULT 1,
    is_new_device BOOLEAN DEFAULT 0,
    is_new_country BOOLEAN DEFAULT 0,
    failed_attempts_24hr INTEGER DEFAULT 0,
    days_since_card_issued INTEGER DEFAULT 365,
    merchant_risk_score REAL DEFAULT 0.0,
    is_high_risk_mcc BOOLEAN DEFAULT 0,
    is_high_risk_country BOOLEAN DEFAULT 0,
    fraud_probability REAL,
    risk_level TEXT,
    decision TEXT,
    rule_flags TEXT,
    model_version TEXT DEFAULT '2.0.0',
    is_fraud INTEGER,
    confirmed_by TEXT,
    confirmed_at TIMESTAMP,
    is_false_positive BOOLEAN DEFAULT 0,
    investigator_notes TEXT,
    processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    feedback_used BOOLEAN DEFAULT 0,
    FOREIGN KEY(tenant_id) REFERENCES tenants(id),
    FOREIGN KEY(customer_id) REFERENCES customers(id),
    FOREIGN KEY(merchant_id) REFERENCES merchants(id)
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT,
    transaction_id TEXT,
    alert_type TEXT,
    severity TEXT,
    title TEXT,
    description TEXT,
    is_resolved BOOLEAN DEFAULT 0,
    resolved_by TEXT,
    resolved_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT,
    transaction_id TEXT,
    customer_id TEXT,
    status TEXT DEFAULT 'open',
    priority TEXT DEFAULT 'medium',
    assigned_to TEXT,
    notes TEXT,
    decision TEXT,
    opened_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    closed_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT,
    user_id INTEGER,
    action TEXT,
    entity_type TEXT,
    entity_id TEXT,
    details TEXT,
    ip_address TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT,
    version TEXT,
    model_type TEXT,
    pr_auc REAL,
    roc_auc REAL,
    f1_score REAL,
    precision_score REAL,
    recall_score REAL,
    training_size INTEGER,
    fraud_rate REAL,
    is_active BOOLEAN DEFAULT 0,
    trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    trained_by TEXT,
    notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_txn_customer  ON transactions(customer_id);
CREATE INDEX IF NOT EXISTS idx_txn_merchant  ON transactions(merchant_id);
CREATE INDEX IF NOT EXISTS idx_txn_tenant    ON transactions(tenant_id);
CREATE INDEX IF NOT EXISTS idx_txn_timestamp ON transactions(timestamp);
CREATE INDEX IF NOT EXISTS idx_txn_decision  ON transactions(decision);
CREATE INDEX IF NOT EXISTS idx_alerts_tenant ON alerts(tenant_id);
CREATE INDEX IF NOT EXISTS idx_cases_status  ON cases(status);
