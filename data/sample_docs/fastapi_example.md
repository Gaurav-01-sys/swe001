# FastAPI Quick Reference

## Minimal App
```python
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/items/{item_id}")
def read_item(item_id: int, q: str = None):
    return {"item_id": item_id, "q": q}
```

## Running the Server
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## Dependencies
Install with:
```bash
pip install fastapi uvicorn
```

## Common Patterns for Agents
- Always create requirements.txt
- Use pydantic models for request/response validation
- Handle CORS if needed for frontend
