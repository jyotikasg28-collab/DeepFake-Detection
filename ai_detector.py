import torch
import torchvision.transforms as T
from PIL import Image
import timm
import numpy as np

# Load pretrained anti-AI model
model = timm.create_model("efficientnet_b0", pretrained=True)
model.classifier = torch.nn.Linear(model.classifier.in_features, 2)
model.load_state_dict(torch.load("ai_detector_effnet.pth", map_location="cpu"))
model.eval()

transform = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])


def detect_ai_image(path):
    img = Image.open(path).convert("RGB")
    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    ai_prob = float(probs[1])   # class 1 = AI
    return ai_prob, ("AI Generated" if ai_prob > 0.6 else "Original")
