import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import os


def load_model(model_path="model.pth"):

    try:
        # Use ResNet18 for light inference
        model = models.resnet18(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, 1)  # Binary classifier head

        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)
            print(f"✅ Model loaded successfully from {model_path}")
        else:
            print(f"⚠️ Model file not found: {model_path}. Using heuristic fallback.")
            return None

        model.eval()
        return model
    except Exception as e:
        print(f"⚠️ Model load error: {e}")
        return None


# -----------------------------
# Predict Single Face
# -----------------------------
def predict_face(model, input_tensor):
    try:
        model.eval()
        with torch.no_grad():
            if input_tensor.ndim == 3:
                input_tensor = input_tensor.unsqueeze(0)  # Add batch dim

            output = model(input_tensor)  # Raw logits
            prob = torch.sigmoid(output).item()  # Convert to 0–1 probability

            return float(prob)

    except Exception as e:
        print(f"⚠️ Prediction error: {e}")
        # Return neutral probability (0.5) if prediction fails
        return 0.5


# -----------------------------
# Optional: Quick Test
# -----------------------------
if __name__ == "__main__":
    # Quick self-test to verify model loading and inference
    print("Testing model.py...")
    model = load_model("model.pth")

    # Create dummy input
    dummy_input = torch.randn(1, 3, 224, 224)
    if model is not None:
        prob = predict_face(model, dummy_input)
        print(f"Test Prediction Probability: {prob:.3f}")
    else:
        print("Model not available — using heuristic fallback.")
