import os
import cv2
import uuid
import sqlite3
from functools import wraps
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from werkzeug.security import generate_password_hash, check_password_hash
from utils.gradcam import predict_and_explain

app = Flask(__name__)
app.secret_key = 'super_secret_key_change_in_production'
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
DB_PATH = 'database.db'

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session or session.get('role') != 'admin':
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated_function

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        conn.close()

        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['role'] = user['role']
            if user['role'] == 'admin':
                return redirect(url_for('admin'))
            return redirect(url_for('index'))
        else:
            flash("Invalid credentials, please try again.")
            
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route("/")
@login_required
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    ext      = os.path.splitext(file.filename)[1]
    filename = f"{uuid.uuid4().hex}{ext}"
    img_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(img_path)

    result = predict_and_explain(img_path)

    heatmap_name = f"heatmap_{filename}"
    heatmap_path = os.path.join(UPLOAD_FOLDER, heatmap_name)
    cv2.imwrite(heatmap_path, result["heatmap"])

    conn = get_db_connection()
    conn.execute('''
        INSERT INTO analysis_history (user_id, image_path, heatmap_path, diagnosis_class, confidence_score, status, action)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (session['user_id'], f"/static/uploads/{filename}", f"/static/uploads/{heatmap_name}", 
          result["class"], round(result["confidence"]), result["treatment"]["status"], result["treatment"]["action"]))
    conn.commit()
    conn.close()

    return jsonify({
        "class"      : result["class"],
        "confidence" : round(result["confidence"], 2),
        "status"     : result["treatment"]["status"],
        "action"     : result["treatment"]["action"],
        "tips"       : result["treatment"]["tips"],
        "original"   : f"/static/uploads/{filename}",
        "heatmap"    : f"/static/uploads/{heatmap_name}"
    })

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        try:
            pass_hash = generate_password_hash(password, method='pbkdf2:sha256')
            conn.execute("INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'user')",
                         (username, pass_hash))
            conn.commit()
            flash("Account created! You can now sign in.")
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash("That username is already taken. Try another.")
        finally:
            conn.close()

    return render_template("register.html")

@app.route("/admin", methods=["GET", "POST"])
@admin_required
def admin():
    conn = get_db_connection()
    if request.method == "POST":
        action = request.form.get("action")
        if action == "delete_user":
            user_id = request.form['user_id']
            if str(user_id) != str(session['user_id']):
                conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
                conn.commit()
                flash("User deleted successfully.")
            else:
                flash("Cannot delete your own admin account.")

    users = conn.execute("SELECT id, username, role FROM users").fetchall()
    conn.close()
    return render_template("admin.html", users=users)

@app.route("/profile")
@login_required
def profile():
    conn = get_db_connection()
    user_id = session['user_id']
    
    # Fetch History
    history = conn.execute("SELECT * FROM analysis_history WHERE user_id = ? ORDER BY timestamp DESC", (user_id,)).fetchall()
    
    # Analytics Breakdown
    total_scans = len(history)
    healthy_count = sum(1 for row in history if 'Healthy' in row['diagnosis_class'])
    mild_count = sum(1 for row in history if 'Mild' in row['diagnosis_class'])
    severe_count = sum(1 for row in history if 'Severe' in row['diagnosis_class'])
    avg_conf = sum(row['confidence_score'] for row in history) / total_scans if total_scans > 0 else 0
    
    stats = {
        'total': total_scans,
        'healthy': healthy_count,
        'mild': mild_count,
        'severe': severe_count,
        'avg_conf': round(avg_conf)
    }
    
    conn.close()
    return render_template("profile.html", history=history, stats=stats)

@app.route("/delete_scan", methods=["POST"])
@login_required
def delete_scan():
    scan_id = request.form.get('scan_id')
    user_id = session['user_id']
    
    conn = get_db_connection()
    scan = conn.execute("SELECT image_path, heatmap_path FROM analysis_history WHERE id = ? AND user_id = ?", (scan_id, user_id)).fetchone()
    
    if scan:
        try:
            conn.execute("DELETE FROM analysis_history WHERE id = ? AND user_id = ?", (scan_id, user_id))
            conn.commit()
            flash("Scan record permanently deleted.", "success")
        except Exception as e:
            flash("Failed to delete record.", "error")
    else:
        flash("Unauthorized action or record not found.", "error")
            
    conn.close()
    return redirect(url_for('profile'))

if __name__ == "__main__":
    app.run(debug=True, port=5000)