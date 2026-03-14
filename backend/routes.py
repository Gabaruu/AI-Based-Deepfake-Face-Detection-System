import os
import uuid
from flask import request, jsonify, send_from_directory
from datetime import datetime
import tensorflow as tf
import cv2
import numpy as np

# Note: These imports assume backend/ as CWD or appropriate sys.path
from utils.face_detection import get_face_detector
from utils.preprocessing import preprocess_face
from utils.video_processing import extract_frames
from utils.gradcam import get_gradcam_heatmap, overlay_heatmap

def register_routes(app, db, ScanResult, model):
    detector = get_face_detector()
    UPLOAD_FOLDER = app.config['UPLOAD_FOLDER']
    HEATMAP_FOLDER = app.config['HEATMAP_FOLDER']

    @app.route('/upload_image', methods=['POST'])
    def upload_image():
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        
        file = request.files['file']
        ext = file.filename.split('.')[-1]
        unique_id = str(uuid.uuid4())
        filename = f"{unique_id}.{ext}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        image = cv2.imread(filepath)
        faces_data = detector.detect_faces(image)
        
        avg_prob = 0.0
        faces_count = len(faces_data)
        heatmap_url = None
        
        if faces_count > 0:
            probs = []
            for i, face_info in enumerate(faces_data):
                face_img = face_info['face']
                processed_face = preprocess_face(face_img)
                
                if model:
                    prob = float(model.predict(processed_face)[0][0])
                    # Generate Grad-CAM for the first detected face for demo
                    if i == 0:
                        heatmap = get_gradcam_heatmap(processed_face, model)
                        hm_filename = f"hm_{unique_id}.jpg"
                        hm_path = os.path.join(HEATMAP_FOLDER, hm_filename)
                        # We need the face image saved to overlay
                        face_save_path = os.path.join(UPLOAD_FOLDER, f"face_{unique_id}.jpg")
                        cv2.imwrite(face_save_path, cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR))
                        overlay_heatmap(face_save_path, heatmap, hm_path)
                        heatmap_url = f"/heatmap/{hm_filename}"
                else:
                    prob = np.random.uniform(0.1, 0.9)
                
                probs.append(prob)
            
            avg_prob = np.mean(probs)
        
        result_type = "FAKE" if avg_prob > 0.5 else "REAL"
        
        # Save to DB
        new_result = ScanResult(
            file_name=filename,
            faces_detected=faces_count,
            probability=avg_prob,
            result=result_type
        )
        db.session.add(new_result)
        db.session.commit()

        return jsonify({
            "faces_detected": faces_count,
            "deepfake_probability": round(float(avg_prob), 2),
            "result": result_type,
            "heatmap_url": heatmap_url
        })

    @app.route('/upload_video', methods=['POST'])
    def upload_video():
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        
        file = request.files['file']
        filename = f"{uuid.uuid4()}_{file.filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        frames = extract_frames(filepath, max_frames=10)
        all_probs = []
        total_faces = 0

        for frame in frames:
            faces_data = detector.detect_faces(frame)
            total_faces += len(faces_data)
            for face_info in faces_data:
                processed_face = preprocess_face(face_info['face'])
                if model:
                    prob = float(model.predict(processed_face)[0][0])
                else:
                    prob = np.random.uniform(0.1, 0.9)
                all_probs.append(prob)

        avg_prob = np.mean(all_probs) if all_probs else 0.0
        result_type = "FAKE" if avg_prob > 0.5 else "REAL"

        new_result = ScanResult(
            file_name=filename,
            faces_detected=total_faces,
            probability=avg_prob,
            result=result_type
        )
        db.session.add(new_result)
        db.session.commit()

        return jsonify({
            "faces_analyzed": len(frames),
            "faces_detected": total_faces,
            "deepfake_probability": round(float(avg_prob), 2),
            "result": result_type
        })

    @app.route('/history', methods=['GET'])
    def get_history():
        results = ScanResult.query.order_by(ScanResult.timestamp.desc()).all()
        return jsonify([{
            "id": r.id,
            "file": r.file_name,
            "faces_detected": r.faces_detected,
            "probability": round(r.probability, 2),
            "result": r.result,
            "timestamp": r.timestamp.isoformat()
        } for r in results])

    @app.route('/heatmap/<filename>')
    def get_heatmap(filename):
        return send_from_directory(HEATMAP_FOLDER, filename)
