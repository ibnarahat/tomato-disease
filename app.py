import os
import io
import json
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

# Keep CPU and memory usage modest on Render.
torch.set_num_threads(1)
DEVICE = torch.device("cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_tomato_model.pth")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")
IMAGE_SIZE = 160
MAX_UPLOAD_MB = 8
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

with open(CLASS_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)

class TomatoCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2)
            )

        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.40),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model = TomatoCNN(len(CLASS_NAMES)).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# User-friendly display names for the ten model classes.
DISPLAY_NAMES = {
    "Tomato___Bacterial_spot": "Bacterial Spot",
    "Tomato___Early_blight": "Early Blight",
    "Tomato___Late_blight": "Late Blight",
    "Tomato___Leaf_Mold": "Leaf Mold",
    "Tomato___Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider Mites",
    "Tomato___Target_Spot": "Target Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato Yellow Leaf Curl Virus",
    "Tomato___Tomato_mosaic_virus": "Tomato Mosaic Virus",
    "Tomato___healthy": "Healthy"
}

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    # Match torchvision ToTensor + ImageNet normalization used in training.
    import numpy as np
    array = np.asarray(image, dtype="float32") / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    tensor = (tensor - MEAN) / STD
    return tensor.unsqueeze(0)

def predict(image):
    tensor = preprocess_image(image)
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
    values, indices = torch.topk(probabilities, k=min(3, len(CLASS_NAMES)))
    results = []
    for score, idx in zip(values.tolist(), indices.tolist()):
        raw_name = CLASS_NAMES[idx]
        results.append({
            "name": DISPLAY_NAMES.get(raw_name, raw_name.replace("Tomato___", "").replace("_", " ")),
            "confidence": round(score * 100, 2)
        })
    return results

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

@app.get("/")
def home():
    return render_template("index.html", result=None, error=None)

@app.post("/predict")
def predict_route():
    uploaded = request.files.get("leaf_image")
    if uploaded is None or uploaded.filename == "":
        return render_template("index.html", result=None, error="Please choose a leaf image first.")

    if not allowed_file(uploaded.filename):
        return render_template("index.html", result=None, error="Please upload a JPG, JPEG, PNG, or WEBP image.")

    try:
        image = Image.open(io.BytesIO(uploaded.read()))
        results = predict(image)
        # Display a prediction as a model estimate, not a confirmed diagnosis.
        return render_template(
            "index.html",
            result=results,
            error=None,
            filename=secure_filename(uploaded.filename)
        )
    except (UnidentifiedImageError, OSError, ValueError):
        return render_template("index.html", result=None, error="The uploaded file could not be read as an image.")

@app.errorhandler(413)
def too_large(_error):
    return render_template(
        "index.html",
        result=None,
        error=f"Image is too large. Maximum upload size is {MAX_UPLOAD_MB} MB."
    ), 413

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "classes": len(CLASS_NAMES)}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
