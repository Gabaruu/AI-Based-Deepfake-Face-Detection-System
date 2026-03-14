import requests
import os

BASE_URL = "http://localhost:5000"

def test_history_endpoint():
    try:
        response = requests.get(f"{BASE_URL}/history")
        assert response.status_code == 200
        assert isinstance(response.json(), list)
        print("History API test passed.")
    except Exception as e:
        print(f"History API test failed: {e}")

if __name__ == "__main__":
    # Note: Requires backend running
    test_history_endpoint()
