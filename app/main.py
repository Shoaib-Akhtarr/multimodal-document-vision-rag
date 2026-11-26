from fastapi import FastAPI
from pydantic import BaseModel
from app.vision.layout_parser import vision_parser

app = FastAPI(title="Multimodal Vision & Layout Table RAG (FinQA)", version="1.0.0")

class TableQuery(BaseModel):
    query: str

@app.get("/health")
def health():
    return {"status": "healthy", "tables_indexed": len(vision_parser.documents)}

@app.post("/api/v1/vision/query-table")
def query_table(req: TableQuery):
    return vision_parser.query_table(req.query)
