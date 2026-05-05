"""
Step 5: Cloud Telemetry Upload API (Flask)
REST API simulating AWS EC2 + Django/Node.js backend for Echo-Gait telemetry.
Endpoints:
  POST /api/telemetry   — upload sensor + gait data
  GET  /api/telemetry   — retrieve latest records
  GET  /api/metrics     — get aggregated gait metrics
  GET  /api/health      — health check

RUN: python Step5_cloud_api/app.py
"""
import os, json, time, sqlite3
from pathlib import Path
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS

DB_PATH = Path(__file__).resolve().parent / "telemetry.db"

app = Flask(__name__)
CORS(app)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            session_id TEXT,
            gait_phase TEXT,
            symmetry_index REAL,
            knee_angle REAL,
            ankle_angle REAL,
            stiffness REAL,
            damping REAL,
            latency_ms REAL,
            raw_sensor_json TEXT
        )
    """)
    conn.commit()
    conn.close()

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "echo-gait-telemetry", "version": "1.0.0"})

@app.route("/api/telemetry", methods=["POST"])
def upload_telemetry():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body"}), 400
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO telemetry (timestamp, session_id, gait_phase, symmetry_index,
                               knee_angle, ankle_angle, stiffness, damping,
                               latency_ms, raw_sensor_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data.get("timestamp", datetime.utcnow().isoformat()),
        data.get("session_id", "default"),
        data.get("gait_phase", "unknown"),
        data.get("symmetry_index", 0.0),
        data.get("knee_angle", 0.0),
        data.get("ankle_angle", 0.0),
        data.get("stiffness", 0.5),
        data.get("damping", 0.5),
        data.get("latency_ms", 0.0),
        json.dumps(data.get("raw_sensors", {})),
    ))
    conn.commit()
    conn.close()
    return jsonify({"status": "ok", "message": "Telemetry recorded"}), 201

@app.route("/api/telemetry", methods=["GET"])
def get_telemetry():
    limit = request.args.get("limit", 100, type=int)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM telemetry ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("""
        SELECT COUNT(*) as total_records,
               AVG(symmetry_index) as avg_symmetry,
               AVG(knee_angle) as avg_knee_angle,
               AVG(ankle_angle) as avg_ankle_angle,
               AVG(latency_ms) as avg_latency,
               MIN(symmetry_index) as min_symmetry,
               MAX(symmetry_index) as max_symmetry
        FROM telemetry
    """).fetchone()
    conn.close()
    if row:
        return jsonify({
            "total_records": row[0], "avg_symmetry": row[1],
            "avg_knee_angle": row[2], "avg_ankle_angle": row[3],
            "avg_latency": row[4], "min_symmetry": row[5], "max_symmetry": row[6],
        })
    return jsonify({"total_records": 0})

@app.route("/api/simulate_upload", methods=["POST"])
def simulate_upload():
    """Bulk upload simulated telemetry data for dashboard testing."""
    import numpy as np
    n = request.args.get("n", 50, type=int)
    conn = sqlite3.connect(DB_PATH)
    phases = ["heel_strike","loading","midstance","terminal_stance","pre_swing","swing"]
    for i in range(n):
        conn.execute("""
            INSERT INTO telemetry (timestamp, session_id, gait_phase, symmetry_index,
                                   knee_angle, ankle_angle, stiffness, damping, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.utcnow().isoformat(),
            "sim_session_001",
            np.random.choice(phases),
            np.random.uniform(0.80, 0.99),
            np.random.uniform(5, 60),
            np.random.uniform(-10, 20),
            np.random.uniform(0.3, 0.8),
            np.random.uniform(0.3, 0.7),
            np.random.uniform(2, 18),
        ))
    conn.commit()
    conn.close()
    return jsonify({"status": "ok", "records_created": n}), 201

if __name__ == "__main__":
    print("="*60)
    print("  ECHO-GAIT Step 5: Cloud Telemetry API")
    print("="*60)
    init_db()
    print(f"  Database: {DB_PATH}")
    print(f"  Starting Flask server on http://localhost:5000")
    print(f"  Endpoints:")
    print(f"    GET  /api/health")
    print(f"    POST /api/telemetry")
    print(f"    GET  /api/telemetry")
    print(f"    GET  /api/metrics")
    print(f"    POST /api/simulate_upload?n=50")
    print(f"\n  To populate test data:")
    print(f"    curl -X POST http://localhost:5000/api/simulate_upload?n=100")
    print(f"\nNEXT (in new terminal): streamlit run Step6_digital_twin/dashboard.py")
    app.run(host="0.0.0.0", port=5000, debug=True)
