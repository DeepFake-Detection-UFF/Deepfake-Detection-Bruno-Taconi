import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
import timm
from utils import process_image
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

CLASSES = ["ORIGINAL", "FACE2FACE", "FACESHIFTER", "FACESWAP", "DEEPFAKEDETECTION", "DEEPFAKES", "NEURALTEXTURES"]

MODEL_PATHS = {
    "convnext": "../models/best_model_convnext_v2.pth",
    "inception": "../models/best_inceptionv3_model_multiclass.h5"
}

class ConvNeXtSingleFrame(nn.Module):
    def __init__(self, num_classes=len(CLASSES)):
        super().__init__()
        base_model = timm.create_model('convnext_base', pretrained=True, num_classes=0) 
        self.backbone = base_model
        in_features = base_model.num_features 
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = self.backbone(x)
        x = self.dropout(x)
        return self.fc(x)


def load_pytorch_model():
    model = ConvNeXtSingleFrame(num_classes=len(CLASSES))
    state_dict = torch.load(MODEL_PATHS["convnext"], map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_pytorch(model, image_bytes):
    tensor = process_image(image_bytes)
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]

    conf, predicted = torch.max(probabilities, 0)
    result = CLASSES[predicted.item()]
    explanation = f"Classificada como {result} com confiança {conf.item():.2f}."

    probs = {cls: float(probabilities[i]) for i, cls in enumerate(CLASSES)}
    return result, explanation, probs

def load_keras_model():
    from tensorflow.keras.models import load_model
    model = load_model(MODEL_PATHS["inception"])
    return model

def predict_keras(model, image_bytes):
    from tensorflow.keras.preprocessing import image
    import io
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    probabilities = model.predict(img_array)[0]
    predicted = np.argmax(probabilities)
    conf = probabilities[predicted]

    result = CLASSES[predicted]
    explanation = f"Classificada como {result} com confiança {conf:.2f}."

    probs = {cls: float(probabilities[i]) for i, cls in enumerate(CLASSES)}
    return result, explanation, probs

def load_model(model_name="convnext"):
    if model_name == "convnext":
        return load_pytorch_model(), "pytorch"
    elif model_name == "inception":
        return load_keras_model(), "keras"
    else:
        raise ValueError(f"Modelo {model_name} não suportado")