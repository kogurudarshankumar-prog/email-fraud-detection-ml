from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import pickle

app = FastAPI()

# ---------------- Static Files ----------------
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------------- Templates ----------------
templates = Jinja2Templates(directory="templates")

# ---------------- Load ML Model Safely ----------------
with open("logistic_regression.pkl", "rb") as f:
    model = pickle.load(f)

with open("feature_extraction.pkl", "rb") as f:
    feature_extraction = pickle.load(f)


# ---------------- Prediction Function ----------------
def predict_mail(text):
    data = feature_extraction.transform([text])
    prediction = model.predict(data)
    return prediction[0]


# ---------------- Home Route ----------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )


# ---------------- Form Submit Route ----------------
@app.post("/", response_class=HTMLResponse)
def analyze(request: Request, mail: str = Form(...)):

    result_pred = predict_mail(mail)

    result = "Ham Mail (Safe Email)" if result_pred == 1 else "Spam Mail"

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "classify": result
        }
    )