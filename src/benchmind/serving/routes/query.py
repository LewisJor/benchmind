"""Natural language query endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from loguru import logger

from benchmind.serving.schemas import QueryRequest, QueryResponse

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def natural_language_query(request: QueryRequest) -> QueryResponse:
    """Process a natural language hockey analytics query.

    Routes the query through intent classification and the RAG pipeline
    to generate a data-grounded answer.
    """
    try:
        from benchmind.intelligence.rag.query_engine import QueryEngine

        engine = QueryEngine()
        result = await engine.query(request.query)

        return QueryResponse(
            query=result.query,
            intent=result.intent,
            answer=result.answer,
            sources=result.sources,
            sql_query=result.sql_query,
        )
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {e}")
