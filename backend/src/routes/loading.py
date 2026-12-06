"""Operational endpoint for the pre-departure large-print loading readback.

Unlike the run/review endpoints this readback is a deterministic planning
product over the seeded W07 batch and the departure manifest; it needs no
database or Redis and contains only station-level counts and synthetic card
ids/probabilities (no reader identity).
"""
from fastapi import APIRouter
from fastapi.responses import Response

from src.services import loading as loading_service

router = APIRouter(prefix="/loading", tags=["Large-print book loading"])


@router.get("/departure-readback")
def departure_readback() -> dict:
    """Per-station sealed/to-pack counts, shortage risk and allocation reasons."""
    return loading_service.build_departure_report()


@router.get("/departure-readback.md", response_class=Response)
def departure_readback_markdown() -> Response:
    report = loading_service.build_departure_report()
    return Response(
        content=loading_service.readback_markdown(report),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'inline; filename="departure-readback-W07.md"'},
    )
