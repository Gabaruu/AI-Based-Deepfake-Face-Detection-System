import os
from flask import Flask
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import tensorflow as tf

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.config['HEATMAP_FOLDER'] = os.path.join(BASE_DIR, 'heatmaps')
app.config['SQLALCHEMY_DATABASE_URI'] = f"sqlite:///{os.path.join(BASE_DIR, 'database', 'results.db')}"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['HEATMAP_FOLDER'], exist_ok=True)
os.makedirs(os.path.dirname(app.config['SQLALCHEMY_DATABASE_URI'].replace('sqlite:///', '')), exist_ok=True)

# Initialize Database
db = SQLAlchemy(app)

class ScanResult(db.Model):
    __tablename__ = 'analysis_results'
    id = db.Column(db.Integer, primary_key=True)
    file_name = db.Column(db.String(255), nullable=False)
    faces_detected = db.Column(db.Integer, default=0)
    probability = db.Column(db.Float, default=0.0)
    result = db.Column(db.String(20), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()

# Load Model
MODEL_PATH = os.path.join(BASE_DIR, '../model/deepfake_model.h5')
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("AI Model loaded successfully.")
except Exception as e:
    print(f"Warning: Model could not be loaded: {e}. Using dummy predictions for demonstration.")
    model = None

# Import and register routes
from routes import register_routes
register_routes(app, db, ScanResult, model)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
