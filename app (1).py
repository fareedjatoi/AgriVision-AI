"""AgriVision AI: single-file backend (FastAPI).

Run:  uvicorn app:app --reload
Sections: 1 Database  2 AI model  3 Security  4 API routes.
The web demo is served from the web/ folder next to this file.
"""
import hashlib
import io
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import bcrypt
import jwt
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from sqlalchemy import (Boolean, DateTime, Float, ForeignKey, String, Text,
                        create_engine, func, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

# ======================================================================
# 1. DATABASE (SQLite by default, MySQL via DATABASE_URL)
# ======================================================================
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./agrivision.db")
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False)


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    phone: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    location: Mapped[str] = mapped_column(String(120), default="")
    password_hash: Mapped[str] = mapped_column(String(100))
    role: Mapped[str] = mapped_column(String(10), default="farmer")  # farmer | admin
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Disease(Base):
    __tablename__ = "diseases"
    id: Mapped[int] = mapped_column(primary_key=True)
    crop: Mapped[str] = mapped_column(String(40), index=True)
    key: Mapped[str] = mapped_column(String(40), index=True)  # must match model label
    name: Mapped[str] = mapped_column(String(100))
    description: Mapped[str] = mapped_column(Text, default="")
    symptoms: Mapped[str] = mapped_column(Text, default="")
    causes: Mapped[str] = mapped_column(Text, default="")
    prevention: Mapped[str] = mapped_column(Text, default="")
    treatment: Mapped[str] = mapped_column(Text, default="")
    verified: Mapped[bool] = mapped_column(Boolean, default=False)  # treatment reviewed by expert


class Diagnosis(Base):
    __tablename__ = "diagnoses"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    crop: Mapped[str] = mapped_column(String(40))
    disease_key: Mapped[str] = mapped_column(String(40), default="")
    disease_name: Mapped[str] = mapped_column(String(100), default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(12))  # likely | uncertain | demo
    image_file: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


# General agronomy text only. Treatment is left empty on purpose: an agriculture
# expert must enter it and tick "verified" in the admin panel before farmers see it.
SEED = [
    ("healthy", "Healthy leaf", "No visible disease symptoms were detected.",
     "Green, even-coloured leaf without spots or pustules.", "-",
     "Keep scouting the field regularly and keep records of any changes."),
    ("yellow_rust", "Yellow (stripe) rust",
     "A fungal disease that spreads quickly in cool, humid weather.",
     "Yellow-orange pustules arranged in stripes along the leaf veins.",
     "Fungal spores carried by wind; favoured by cool nights and moisture.",
     "Use resistant varieties, sow on time, remove volunteer wheat, avoid excess nitrogen, scout often."),
    ("brown_rust", "Brown (leaf) rust",
     "A fungal disease that reduces leaf area and grain filling.",
     "Small, round, orange-brown pustules scattered mostly on the upper leaf surface.",
     "Fungal spores spread by wind; favoured by mild, humid conditions.",
     "Use resistant varieties, sow on time, remove volunteer wheat, avoid excess nitrogen, scout often."),
    ("septoria", "Septoria leaf blotch",
     "A fungal leaf disease that survives on crop residue.",
     "Irregular yellow to brown blotches, often with tiny black dots inside.",
     "Spores carried by rain splash from infected residue.",
     "Rotate crops, manage crop residue, use clean seed and resistant varieties."),
    ("powdery_mildew", "Powdery mildew",
     "A fungal disease favoured by dense crops and humid, cool weather.",
     "White to grey powdery growth on leaves and stems.",
     "Airborne spores; favoured by dense stands and high nitrogen.",
     "Avoid very dense sowing and excess nitrogen, use resistant varieties, scout often."),
]


def seed(db):
    if db.scalar(select(Disease.id).limit(1)):
        return
    for key, name, desc, sym, cause, prev in SEED:
        db.add(Disease(crop="Wheat", key=key, name=name, description=desc,
                       symptoms=sym, causes=cause, prevention=prev))
    db.commit()


# ======================================================================
# 2. AI MODEL
# REAL MODE: put a trained Keras model at model/wheat_model.keras (and optionally
# model/labels.json). It must take a 224x224x3 float32 image in 0-255 range (keep
# preprocessing inside the model) and output softmax probabilities.
# DEMO MODE (no model file): returns a flagged placeholder, NOT a real prediction.
# ======================================================================
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "model/wheat_model.keras"))
LABELS_PATH = Path(os.environ.get("LABELS_PATH", "model/labels.json"))
CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.70"))
FALLBACK_LABELS = ["healthy", "yellow_rust", "brown_rust", "septoria", "powdery_mildew"]


class Classifier:
    def __init__(self):
        self.model = None
        self.labels = FALLBACK_LABELS
        if LABELS_PATH.exists():
            self.labels = json.loads(LABELS_PATH.read_text())
        if MODEL_PATH.exists():
            try:
                import tensorflow as tf  # imported only when a model is present
                self.model = tf.keras.models.load_model(MODEL_PATH)
            except Exception as e:  # noqa: BLE001
                print(f"[ml] Could not load model ({e}); running in DEMO mode.")

    @property
    def demo_mode(self):
        return self.model is None

    def predict(self, img):
        if self.model is None:
            h = hashlib.sha256(img.resize((64, 64)).tobytes()).digest()
            label = self.labels[h[0] % len(self.labels)]
            return {"label": label, "confidence": round(0.55 + h[1] / 255 * 0.4, 3),
                    "top3": [], "demo_mode": True}
        import numpy as np
        x = np.asarray(img.convert("RGB").resize((224, 224)), dtype="float32")[None]
        probs = self.model.predict(x, verbose=0)[0]
        order = probs.argsort()[::-1][:3]
        top3 = [{"label": self.labels[i], "confidence": round(float(probs[i]), 3)} for i in order]
        return {"label": top3[0]["label"], "confidence": top3[0]["confidence"],
                "top3": top3, "demo_mode": False}


classifier = Classifier()


# ======================================================================
# 3. SECURITY (bcrypt passwords, JWT login)
# ======================================================================
SECRET = os.environ.get("SECRET_KEY", "dev-only-change-me")
bearer = HTTPBearer(auto_error=False)


def hash_pw(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def check_pw(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode(), hashed.encode())


def make_token(user: User) -> str:
    return jwt.encode({"sub": str(user.id), "exp": int(time.time()) + 7 * 86400},
                      SECRET, algorithm="HS256")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def current_user(cred: HTTPAuthorizationCredentials = Depends(bearer), db=Depends(get_db)) -> User:
    if not cred:
        raise HTTPException(401, "Please log in.")
    try:
        data = jwt.decode(cred.credentials, SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(401, "Session expired. Please log in again.")
    user = db.get(User, int(data["sub"]))
    if not user:
        raise HTTPException(401, "Account not found.")
    return user


def admin_user(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(403, "Admins only.")
    return user


# ======================================================================
# 4. API ROUTES
# ======================================================================
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", "uploads"))
MAX_BYTES = 8 * 1024 * 1024
SUPPORTED_CROPS = ["Wheat"]
EXPERT_NOTE = ("Treatment advice is waiting for expert verification. "
               "Please consult your local agriculture officer before spraying anything.")


@asynccontextmanager
async def lifespan(_app):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed(db)
        phone, pw = os.environ.get("ADMIN_PHONE", "03000000000"), os.environ.get("ADMIN_PASSWORD")
        if pw and not db.scalar(select(User).where(User.phone == phone)):
            db.add(User(name="Administrator", phone=phone, password_hash=hash_pw(pw), role="admin"))
            db.commit()
        elif not pw:
            print("[startup] ADMIN_PASSWORD not set: no admin account created.")
    yield


app = FastAPI(title="AgriVision AI", lifespan=lifespan)


# ---------- schemas ----------
class RegisterIn(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    phone: str = Field(pattern=r"^\+?\d{10,15}$")
    location: str = Field(default="", max_length=120)
    password: str = Field(min_length=8, max_length=72)


class LoginIn(BaseModel):
    phone: str
    password: str = Field(max_length=72)


class DiseaseUpdate(BaseModel):
    description: str | None = None
    symptoms: str | None = None
    causes: str | None = None
    prevention: str | None = None
    treatment: str | None = None
    verified: bool | None = None


def disease_out(d: Disease) -> dict:
    return {"key": d.key, "name": d.name, "description": d.description, "symptoms": d.symptoms,
            "causes": d.causes, "prevention": d.prevention,
            "treatment": d.treatment if d.verified and d.treatment else None,
            "treatment_note": None if d.verified and d.treatment else EXPERT_NOTE}


# ---------- auth ----------
@app.post("/api/auth/register")
def register(body: RegisterIn, db=Depends(get_db)):
    if db.scalar(select(User).where(User.phone == body.phone)):
        raise HTTPException(409, "This phone number is already registered.")
    user = User(name=body.name.strip(), phone=body.phone, location=body.location.strip(),
                password_hash=hash_pw(body.password))
    db.add(user)
    db.commit()
    return {"token": make_token(user), "name": user.name, "role": user.role}


@app.post("/api/auth/login")
def login(body: LoginIn, db=Depends(get_db)):
    user = db.scalar(select(User).where(User.phone == body.phone))
    if not user or not check_pw(body.password, user.password_hash):
        raise HTTPException(401, "Wrong phone number or password.")
    return {"token": make_token(user), "name": user.name, "role": user.role}


@app.get("/api/me")
def me(user: User = Depends(current_user)):
    return {"name": user.name, "phone": user.phone, "location": user.location, "role": user.role}


@app.get("/api/crops")
def crops():
    return {"crops": SUPPORTED_CROPS, "demo_mode": classifier.demo_mode}


# ---------- diagnosis (Modules 3, 4, 5, 6) ----------
@app.post("/api/diagnose")
async def diagnose(crop: str = Form(...), image: UploadFile = File(...),
                   user: User = Depends(current_user), db=Depends(get_db)):
    if crop not in SUPPORTED_CROPS:
        raise HTTPException(400, f"Supported crops: {', '.join(SUPPORTED_CROPS)}.")
    raw = await image.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 8 MB.")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "This file is not a valid image.")
    if min(img.size) < 128:
        raise HTTPException(400, "Image is too small. Take a closer, clearer photo of one leaf.")

    pred = classifier.predict(img)
    status = "demo" if pred["demo_mode"] else ("likely" if pred["confidence"] >= CONF_THRESHOLD else "uncertain")

    fname = f"{uuid.uuid4().hex}.jpg"
    img.thumbnail((1280, 1280))
    img.save(UPLOAD_DIR / fname, format="JPEG", quality=88)  # re-encoding drops EXIF/GPS data

    disease = db.scalar(select(Disease).where(Disease.crop == crop, Disease.key == pred["label"]))
    shown = disease if status != "uncertain" else None
    rec = Diagnosis(user_id=user.id, crop=crop, disease_key=pred["label"],
                    disease_name=disease.name if disease else pred["label"],
                    confidence=pred["confidence"], status=status, image_file=fname)
    db.add(rec)
    db.commit()
    message = None
    if status == "uncertain":
        message = ("The system is not sure about this image. Take another clear photo of one "
                   "affected leaf in daylight, or ask an agriculture officer to check it.")
    return {"id": rec.id, "status": status, "demo_mode": pred["demo_mode"], "crop": crop,
            "confidence": pred["confidence"], "disease": disease_out(shown) if shown else None,
            "message": message}


@app.get("/api/history")
def history(user: User = Depends(current_user), db=Depends(get_db)):
    rows = db.scalars(select(Diagnosis).where(Diagnosis.user_id == user.id)
                      .order_by(Diagnosis.id.desc()).limit(100)).all()
    return [{"id": r.id, "crop": r.crop, "disease_name": r.disease_name, "confidence": r.confidence,
             "status": r.status, "created_at": r.created_at.isoformat()} for r in rows]


@app.get("/api/history/{diag_id}/image")
def history_image(diag_id: int, user: User = Depends(current_user), db=Depends(get_db)):
    r = db.get(Diagnosis, diag_id)
    if not r or (r.user_id != user.id and user.role != "admin"):
        raise HTTPException(404, "Not found.")
    return FileResponse(UPLOAD_DIR / r.image_file, media_type="image/jpeg")


# ---------- admin (Modules 7, 8) ----------
@app.get("/api/admin/stats")
def stats(_: User = Depends(admin_user), db=Depends(get_db)):
    farmers = db.scalar(select(func.count()).select_from(User).where(User.role == "farmer"))
    total = db.scalar(select(func.count()).select_from(Diagnosis))
    top = db.execute(select(Diagnosis.disease_name, func.count()).where(Diagnosis.status == "likely")
                     .group_by(Diagnosis.disease_name).order_by(func.count().desc()).limit(5)).all()
    by_crop = db.execute(select(Diagnosis.crop, func.count()).group_by(Diagnosis.crop)).all()
    recent = db.execute(select(Diagnosis, User.name).join(User, User.id == Diagnosis.user_id)
                        .order_by(Diagnosis.id.desc()).limit(10)).all()
    return {"farmers": farmers, "diagnoses": total,
            "top_diseases": [{"name": n, "count": c} for n, c in top],
            "by_crop": [{"crop": n, "count": c} for n, c in by_crop],
            "recent": [{"farmer": n, "disease": d.disease_name, "status": d.status,
                        "confidence": d.confidence, "at": d.created_at.isoformat()} for d, n in recent]}


@app.get("/api/admin/diseases")
def admin_diseases(_: User = Depends(admin_user), db=Depends(get_db)):
    return [{"id": d.id, "crop": d.crop, "key": d.key, "name": d.name, "description": d.description,
             "symptoms": d.symptoms, "causes": d.causes, "prevention": d.prevention,
             "treatment": d.treatment, "verified": d.verified}
            for d in db.scalars(select(Disease).order_by(Disease.id))]


@app.put("/api/admin/diseases/{disease_id}")
def update_disease(disease_id: int, body: DiseaseUpdate, _: User = Depends(admin_user), db=Depends(get_db)):
    d = db.get(Disease, disease_id)
    if not d:
        raise HTTPException(404, "Disease not found.")
    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(d, field, value)
    db.commit()
    return {"ok": True}


@app.get("/api/health")
def health():
    return {"ok": True, "demo_mode": classifier.demo_mode}


app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent / "web", html=True), name="web")
