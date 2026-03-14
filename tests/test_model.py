import os
import tensorflow as tf
import numpy as np

def test_model_loading():
    model_path = os.path.join(os.path.dirname(__file__), '../model/deepfake_model.h5')
    if not os.path.exists(model_path):
        print(f"Skipping model test: {model_path} not found.")
        return
    
    try:
        model = tf.keras.models.load_model(model_path)
        assert model is not None
        print("Model loading test passed.")
    except Exception as e:
        print(f"Model loading test failed: {e}")

def test_prediction_shape():
    model_path = os.path.join(os.path.dirname(__file__), '../model/deepfake_model.h5')
    if not os.path.exists(model_path):
        return
        
    model = tf.keras.models.load_model(model_path)
    dummy_input = np.random.rand(1, 128, 128, 3).astype('float32')
    prediction = model.predict(dummy_input)
    assert prediction.shape == (1, 1)
    print("Prediction shape test passed.")

if __name__ == "__main__":
    test_model_loading()
    test_prediction_shape()
