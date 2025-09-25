from fastapi import FastAPI, File, UploadFile
from model import load_model, predict, predict_keras, predict_pytorch
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Fake Image Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = load_model()

@app.post("/predict/")
async def predict_image(
    file: UploadFile = File(...),
    model_name: str = Query("convnext", enum=["convnext", "inception"])
):
    image_bytes = await file.read()
    model, framework = load_model(model_name)

    if framework == "pytorch":
        result, explanation, probs = predict_pytorch(model, image_bytes)
    elif framework == "keras":
        result, explanation, probs = predict_keras(model, image_bytes)

    return {
        "prediction": result,
        "explanation": explanation,
        "probabilities": probs,
        "model": model_name
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
