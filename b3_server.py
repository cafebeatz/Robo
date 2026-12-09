"""Aplicação FastAPI independente do B3 Radar.

Não importa broker.py, strategy.py nem conecta ao MongoDB do backend legado.
O módulo b3_analyzer.py fornece as rotas de ingestão e análise paper.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from b3_analyzer import router as b3_router

ROOT_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="B3 Radar",
    description="Recepção de ticks B3 e geração de sinais analíticos em modo paper.",
    version="1.0.0",
)

app.include_router(b3_router, prefix="/api")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(ROOT_DIR / "index.html", media_type="text/html")


@app.get("/api/health", tags=["Health"])
async def health():
    return JSONResponse({
        "service": "B3 Radar",
        "status": "ok",
        "mode": "PAPER_ONLY",
        "orders_enabled": False,
    })
