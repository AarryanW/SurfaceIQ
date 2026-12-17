from io import BytesIO
from pathlib import Path
import os
from fastapi import FastAPI,File,UploadFile,HTTPException,Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from PIL import Image,UnidentifiedImageError
from .database import Base,engine,SessionLocal
from .models import Inspection
from ml.inference import Predictor
Base.metadata.create_all(bind=engine)
app=FastAPI(title="Industrial Defect Detection API",version="1.0.0")
cors_origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_methods=["*"], allow_headers=["*"])
predictor=None
def db_session():
    db=SessionLocal()
    try: yield db
    finally: db.close()
@app.get("/health")
def health(): return {"status":"ok","model_loaded":predictor is not None}
@app.post("/api/v1/predict")
async def predict(file:UploadFile=File(...),db:Session=Depends(db_session)):
    global predictor
    if file.content_type not in {"image/bmp","image/png","image/jpeg","image/tiff","application/octet-stream"}:
        raise HTTPException(415,"Upload BMP, PNG, JPEG or TIFF.")
    content=await file.read()
    if len(content)>10*1024*1024: raise HTTPException(413,"Maximum upload size is 10 MB.")
    try:
        image=Image.open(BytesIO(content)); image.verify(); image=Image.open(BytesIO(content))
    except (UnidentifiedImageError,OSError): raise HTTPException(400,"Invalid image.")
    if predictor is None:
        try: predictor=Predictor()
        except FileNotFoundError as e: raise HTTPException(503,str(e))
    result=predictor.predict(image)
    row=Inspection(filename=Path(file.filename or "upload").name,predicted_class=result["predicted_class"],
                   confidence=result["confidence"],probabilities=result["probabilities"])
    db.add(row); db.commit(); db.refresh(row); result["inspection_id"]=row.id
    return result
@app.get("/api/v1/inspections")
def history(limit:int=50,db:Session=Depends(db_session)):
    rows=db.query(Inspection).order_by(Inspection.id.desc()).limit(max(1,min(limit,200))).all()
    return [{"id":r.id,"filename":r.filename,"predicted_class":r.predicted_class,"confidence":r.confidence,
             "probabilities":r.probabilities,"created_at":r.created_at.isoformat()} for r in rows]
