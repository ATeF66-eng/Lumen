"""FastAPI application for reading runs and events and recording human reviews."""

from __future__ import annotations

import logging
from datetime import date as date_type

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse

from lumen import __version__
from lumen.api.auth import ApiRole, require_role
from lumen.api.schemas import (
    EventListResponse,
    HealthResponse,
    MachineTelemetryListResponse,
    PurgeRequest,
    PurgeResponse,
    ReviewRequest,
    ReviewResponse,
)
from lumen.config import Settings, get_settings
from lumen.schemas import (
    AuditEntry,
    Event,
    EventType,
    MachineStateRecord,
    ReviewStatus,
    RunManifest,
)
from lumen.storage import (
    DuplicateRunError,
    EventFilter,
    EventNotFoundError,
    InvalidReviewError,
    Repository,
)

logger = logging.getLogger(__name__)


def create_app(
    *,
    settings: Settings | None = None,
    repository: Repository | None = None,
) -> FastAPI:
    """Build the API app. Tests inject a temporary settings object and repository."""
    resolved_settings = settings or get_settings()
    if resolved_settings.is_public_demo:
        raise RuntimeError(
            "The Lumen API is disabled in public demonstration mode because it exposes "
            "write endpoints. Unset LUMEN_DEMO_MODE=public to serve the API."
        )
    resolved_repository = repository or Repository.from_url(resolved_settings.effective_database_url)
    resolved_repository.initialize()

    app = FastAPI(
        title="Lumen API",
        version=__version__,
        description=(
            "Read candidate events and evidence, and record human reviews. "
            "Events are observations, not conclusions."
        ),
    )
    app.state.settings = resolved_settings
    app.state.repository = resolved_repository

    if not resolved_settings.has_auth_configured:
        logger.warning("LUMEN_API_KEY is not set; the local API is unauthenticated")

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        try:
            request.app.state.repository.ping()
        except Exception as exc:
            logger.exception("database health check failed")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"database unavailable: {exc}",
            ) from exc
        return HealthResponse(status="ok", database="ok", version=__version__)

    @app.post("/runs", response_model=RunManifest, status_code=status.HTTP_201_CREATED)
    def create_run(
        manifest: RunManifest,
        request: Request,
        _: str = Depends(require_role(ApiRole.ADMIN)),
    ) -> RunManifest:
        settings_value: Settings = request.app.state.settings
        output_root = settings_value.output_dir.resolve()
        target = (output_root / manifest.run_id).resolve()
        if target == output_root or not target.is_relative_to(output_root):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="run_id must stay within LUMEN_OUTPUT_DIR",
            )
        try:
            request.app.state.repository.save_run(manifest, target)
        except DuplicateRunError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        return manifest

    @app.get("/events", response_model=EventListResponse)
    def list_events(
        request: Request,
        event_date: date_type | None = Query(default=None, alias="date"),
        camera_id: str | None = Query(default=None),
        zone_id: str | None = Query(default=None),
        event_type: EventType | None = Query(default=None),
        review_status: ReviewStatus | None = Query(default=None),
        run_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        _: str = Depends(require_role(ApiRole.VIEWER)),
    ) -> EventListResponse:
        items, total = request.app.state.repository.list_events(
            EventFilter(
                date=event_date,
                camera_id=camera_id,
                zone_id=zone_id,
                event_type=event_type,
                review_status=review_status,
                run_id=run_id,
                limit=limit,
                offset=offset,
            )
        )
        return EventListResponse(items=items, total=total, limit=limit, offset=offset)

    @app.get("/events/{event_id}", response_model=Event)
    def get_event(
        event_id: str,
        request: Request,
        _: str = Depends(require_role(ApiRole.VIEWER)),
    ) -> Event:
        event = request.app.state.repository.get_event(event_id)
        if event is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"event not found: {event_id}",
            )
        return event

    @app.get("/events/{event_id}/audit", response_model=list[AuditEntry])
    def list_audit(
        event_id: str,
        request: Request,
        _: str = Depends(require_role(ApiRole.VIEWER)),
    ) -> list[AuditEntry]:
        try:
            return request.app.state.repository.list_audit(event_id)
        except EventNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    @app.patch("/events/{event_id}/review", response_model=ReviewResponse)
    def review_event(
        event_id: str,
        body: ReviewRequest,
        request: Request,
        actor: str = Depends(require_role(ApiRole.REVIEWER)),
    ) -> ReviewResponse:
        try:
            event, audit = request.app.state.repository.review_event(
                event_id,
                body.review_status,
                note=body.note,
                actor=actor,
            )
        except EventNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except InvalidReviewError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return ReviewResponse(event=event, audit=audit)

    @app.get("/clips/{clip_id}")
    def get_clip(
        clip_id: str,
        request: Request,
        _: str = Depends(require_role(ApiRole.VIEWER)),
    ) -> FileResponse:
        clip = request.app.state.repository.get_clip(clip_id)
        if clip is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"clip not found: {clip_id}",
            )
        path = Repository.resolve_clip_path(clip)
        if path is None or not path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"clip file not found: {clip_id}",
            )
        return FileResponse(path, media_type="video/mp4")

    @app.post("/retention/purge", response_model=PurgeResponse)
    def purge_retention(
        body: PurgeRequest,
        request: Request,
        actor: str = Depends(require_role(ApiRole.ADMIN)),
    ) -> PurgeResponse:
        result = request.app.state.repository.purge(
            body.older_than_days,
            dry_run=body.dry_run,
            actor=actor,
        )
        return PurgeResponse(
            dry_run=result.dry_run,
            older_than_days=body.older_than_days,
            cutoff=result.cutoff,
            events=result.events,
            clips=result.clips,
            keyframes=result.keyframes,
            missing_files=result.missing_files,
            unsafe_paths=result.unsafe_paths,
        )

    @app.post(
        "/telemetry/machine-state",
        response_model=MachineStateRecord,
        status_code=status.HTTP_201_CREATED,
    )
    def ingest_machine_state(
        record: MachineStateRecord,
        request: Request,
        _: str = Depends(require_role(ApiRole.ADMIN)),
    ) -> MachineStateRecord:
        return request.app.state.repository.save_machine_state(record)

    @app.get("/telemetry/machine-states", response_model=MachineTelemetryListResponse)
    def list_machine_states(
        request: Request,
        workstation_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        _: str = Depends(require_role(ApiRole.VIEWER)),
    ) -> MachineTelemetryListResponse:
        items = request.app.state.repository.list_machine_states(
            workstation_id=workstation_id,
            limit=limit,
        )
        return MachineTelemetryListResponse(items=items)

    return app
