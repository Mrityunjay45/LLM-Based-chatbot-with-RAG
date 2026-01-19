# app/main.py

from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from app.rag import generate_answer, initialize_models
import uuid

app = FastAPI()

responses = {}  # in-memory store

class QueryRequest(BaseModel):
    query: str

@app.on_event("startup")
def startup():
    initialize_models()

def run_rag(task_id: str, query: str):
    answer, _ = generate_answer(query)
    responses[task_id] = answer

@app.post("/ask")
def ask_question(data: QueryRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    responses[task_id] = "processing"
    background_tasks.add_task(run_rag, task_id, data.query)
    return {"task_id": task_id}

@app.get("/result/{task_id}")
def get_result(task_id: str):
    return {"status": responses.get(task_id, "unknown")}
