"""FastAPI application for reading runs and events, recording human reviews, and managing auth."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import date as date_type

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from lumen import __version__
from lumen.api.auth import (
    extract_client_ip,
    extract_request_id,
    require_authenticated_user,
    require_permission,
)
from lumen.api.live import router as live_router
from lumen.api.schemas import (
    AdminResetPasswordRequest,
    ApiKeyResponse,
    AuthMeResponse,
    CameraGrantsRequest,
    ChangePasswordRequest,
    CreateApiKeyRequest,
    CreateApiKeyResponse,
    CreateUserRequest,
    EventListResponse,
    HealthResponse,
    LoginRequest,
    LoginResponse,
    LogoutResponse,
    MachineTelemetryListResponse,
    PurgeRequest,
    PurgeResponse,
    ReviewRequest,
    ReviewResponse,
    SecurityAuditResponse,
    SessionResponse,
    UpdateRoleRequest,
    UserResponse,
)
from lumen.auth.audit import (
    SecurityAuditEntry,
    SecurityAuditError,
    add_security_audit_in_session,
)
from lumen.auth.context import AuthContext
from lumen.auth.passwords import PasswordPolicyError
from lumen.auth.rbac import Permission
from lumen.auth.redaction import redact_audit_for_context, redact_event_for_context
from lumen.auth.service import (
    ApiKeyNotFoundError,
    ApiKeyRecord,
    AuthConfigError,
    AuthConflictError,
    AuthenticationError,
    AuthService,
    DuplicateUserError,
    SessionNotFoundError,
    SessionRecord,
    UserNotFoundError,
    UserRecord,
)
from lumen.auth.startup import ensure_auth_startup
from lumen.config import Settings, get_settings, is_loopback_host
from lumen.pipeline.manifest import relative_display_path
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
from lumen.storage.db import Database
from lumen.storage.secure_files import (
    API_PRIVATE_MEDIA_HEADERS,
    PrivateMediaResponse,
    UnsafeEvidencePathError,
    open_confined_regular_file,
    validate_relative_evidence_path,
    validate_unnormalized_root,
)

logger = logging.getLogger(__name__)

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_TOKEN_SHAPED_REQUEST_ID_RE = re.compile(r"(?:lmn1\.|lmn_k_)", re.IGNORECASE)
_REDACTED_RUN_ERROR = "Diagnostic details withheld."


def _safe_request_id(raw_value: str) -> str:
    candidate = raw_value.strip()
    if (
        _SAFE_REQUEST_ID_RE.fullmatch(candidate)
        and not _TOKEN_SHAPED_REQUEST_ID_RE.search(candidate)
    ):
        return candidate
    return uuid.uuid4().hex[:16]


def _to_user_response(user: UserRecord) -> UserResponse:
    return UserResponse(
        user_id=user.user_id,
        username=user.username,
        email=user.email,
        display_name=user.display_name,
        role=user.role,
        is_active=user.is_active,
        last_login_at=user.last_login_at,
        created_at=user.created_at,
        updated_at=user.updated_at,
    )


def _to_session_response(sess: SessionRecord) -> SessionResponse:
    return SessionResponse(
        session_id=sess.session_id,
        user_id=sess.user_id,
        auth_method=sess.auth_method,
        ip_address=sess.ip_address,
        created_at=sess.created_at,
        last_seen_at=sess.last_seen_at,
        expires_at=sess.expires_at,
        revoked_at=sess.revoked_at,
        revoked_reason=sess.revoked_reason,
    )


def _to_api_key_response(key: ApiKeyRecord) -> ApiKeyResponse:
    return ApiKeyResponse(
        key_id=key.key_id,
        user_id=key.user_id,
        name=key.name,
        key_prefix=key.key_prefix,
        scopes=list(key.scopes) if key.scopes is not None else None,
        expires_at=key.expires_at,
        revoked_at=key.revoked_at,
        last_used_at=key.last_used_at,
        created_by_user_id=key.created_by_user_id,
        created_at=key.created_at,
    )


def _to_security_audit_response(entry: SecurityAuditEntry) -> SecurityAuditResponse:
    return SecurityAuditResponse(
        audit_id=entry.audit_id,
        event_uuid=entry.event_uuid,
        actor_user_id=entry.actor_user_id,
        actor_label=entry.actor_label,
        action=entry.action,
        target_type=entry.target_type,
        target_id=entry.target_id,
        outcome=entry.outcome,
        request_id=entry.request_id,
        source_ip=entry.source_ip,
        metadata=entry.metadata,
        created_at=entry.created_at,
    )


def create_app(
    *,
    settings: Settings | None = None,
    repository: Repository | None = None,
    auth_service: AuthService | None = None,
) -> FastAPI:
    """Build the API app. Tests inject a temporary settings object and repository."""
    resolved_settings = settings or get_settings()
    if resolved_settings.is_public_demo:
        raise RuntimeError(
            "The Lumen API is disabled in public demonstration mode because it exposes "
            "write endpoints. Set LUMEN_DEMO_MODE=normal to serve the API."
        )
    resolved_repository = repository or Repository.from_url(resolved_settings.effective_database_url)
    resolved_repository.initialize()

    if auth_service is not None:
        resolved_auth_service = auth_service
    elif (
        resolved_settings.auth_database_url is not None
        and resolved_settings.auth_database_url.strip()
        and resolved_settings.auth_database_url.strip() != resolved_repository.database_url
    ):
        auth_db = Database(resolved_settings.effective_auth_database_url)
        auth_db.create_all()
        resolved_auth_service = AuthService(auth_db, resolved_settings)
    else:
        resolved_auth_service = AuthService(resolved_repository.database, resolved_settings)

    # Fail closed before serving traffic: per-user authentication, when active,
    # must have a usable administrator. This also performs explicitly configured
    # environment bootstrap idempotently. Public mode returned above.
    ensure_auth_startup(resolved_settings, resolved_auth_service)

    if not resolved_settings.has_auth_configured and not resolved_auth_service.has_users():
        if resolved_settings.allow_insecure_local_api:
            if (
                resolved_settings.deployment_profile != "local"
                or not is_loopback_host(resolved_settings.host)
                or resolved_settings.trusted_proxy_headers
            ):
                raise RuntimeError(
                    "LUMEN_ALLOW_INSECURE_LOCAL_API=1 is only allowed with "
                    "LUMEN_DEPLOYMENT_PROFILE=local, a loopback LUMEN_HOST, and "
                    "LUMEN_TRUSTED_PROXY_HEADERS=0."
                )
            logger.warning(
                "Explicit local unauthenticated API development mode is enabled; "
                "unauthenticated ADMIN access is restricted to direct loopback clients."
            )
        elif not is_loopback_host(resolved_settings.host):
            raise RuntimeError(
                f"Refusing to configure API on non-loopback host {resolved_settings.host!r} "
                "without authentication. Configure LUMEN_AUTH_ENABLED=1 with "
                "LUMEN_AUTH_SECRET or static API keys."
            )
        else:
            logger.warning(
                "No API authentication is configured; protected endpoints will reject "
                "unauthenticated requests. Configure LUMEN_AUTH_ENABLED=1 with "
                "LUMEN_AUTH_SECRET, or explicitly set LUMEN_ALLOW_INSECURE_LOCAL_API=1 "
                "for loopback-only local development."
            )

    app = FastAPI(
        title="Lumen API",
        version=__version__,
        description=(
            "Read candidate events and evidence, and record human reviews. "
            "Events are observations, not conclusions."
        ),
    )
    if resolved_settings.live_ingestion_enabled:
        app.include_router(live_router)
    app.state.settings = resolved_settings
    app.state.repository = resolved_repository
    app.state.auth_service = resolved_auth_service

    @app.middleware("http")
    async def _request_id_middleware(request: Request, call_next: object) -> Response:
        req_id = _safe_request_id(request.headers.get("X-Request-ID", ""))
        request.state.request_id = req_id
        try:
            response: Response = await call_next(request)  # type: ignore[operator]
        except Exception as exc:
            logger.error("request failed request_id=%s error_type=%s", req_id, type(exc).__name__)
            response = JSONResponse(status_code=500, content={"detail": "Internal Server Error"})
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # A missing field can put the entire request body, including passwords, in input.
        errors = [
            {key: error[key] for key in ("loc", "msg", "type")}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        try:
            request.app.state.repository.ping()
        except Exception as exc:
            logger.warning("database health check failed")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="database unavailable: [REDACTED]",
            ) from exc
        return HealthResponse(status="ok", database="ok", version=__version__)

    @app.post("/auth/login", response_model=LoginResponse)
    def login(body: LoginRequest, request: Request) -> LoginResponse:
        service: AuthService = request.app.state.auth_service
        settings_val: Settings = request.app.state.settings
        try:
            issued = service.authenticate_password(
                identifier=body.username,
                password=body.password,
                auth_method="api_bearer",
                source_ip=extract_client_ip(request, settings_val),
                user_agent=request.headers.get("User-Agent"),
                request_id=extract_request_id(request),
            )
        except AuthConfigError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except AuthenticationError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        return LoginResponse(
            access_token=issued.token,
            expires_at=issued.session.expires_at,
            session_id=issued.session.session_id,
            user=_to_user_response(issued.user),
        )

    @app.post("/auth/logout", response_model=LogoutResponse)
    def logout(
        request: Request,
        ctx: AuthContext = Depends(require_authenticated_user),
    ) -> LogoutResponse:
        service: AuthService = request.app.state.auth_service
        settings_val: Settings = request.app.state.settings
        auth_header = request.headers.get("Authorization", "")
        _, _, token = auth_header.partition(" ")
        if not token.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="logout requires a bearer session token",
            )
        revoked = service.logout_session(
            token.strip(),
            source_ip=ctx.source_ip or extract_client_ip(request, settings_val),
            request_id=ctx.request_id or extract_request_id(request),
        )
        return LogoutResponse(revoked=revoked)

    @app.get("/auth/me", response_model=AuthMeResponse)
    def auth_me(ctx: AuthContext = Depends(require_authenticated_user)) -> AuthMeResponse:
        return AuthMeResponse(
            user_id=ctx.user_id,
            username=ctx.username,
            display_name=ctx.display_name,
            role=ctx.role,
            permissions=sorted(ctx.permissions, key=lambda item: item.value),
            auth_method=ctx.auth_method,
            session_id=ctx.session_id,
            api_key_id=ctx.api_key_id,
        )

    @app.post("/auth/password", response_model=UserResponse)
    def change_own_password(
        body: ChangePasswordRequest,
        request: Request,
        ctx: AuthContext = Depends(require_authenticated_user),
    ) -> UserResponse:
        if ctx.user_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="static API keys do not support password updates",
            )
        service: AuthService = request.app.state.auth_service
        try:
            updated = service.change_password(
                ctx.user_id,
                new_password=body.new_password,
                current_password=body.current_password,
                actor=ctx,
            )
        except UserNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except AuthenticationError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
        except (PasswordPolicyError, AuthConflictError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return _to_user_response(updated)

    @app.get("/auth/sessions", response_model=list[SessionResponse])
    def list_own_sessions(
        request: Request,
        ctx: AuthContext = Depends(require_authenticated_user),
    ) -> list[SessionResponse]:
        if ctx.user_id is None:
            return []
        service: AuthService = request.app.state.auth_service
        return [_to_session_response(s) for s in service.list_sessions(user_id=ctx.user_id)]

    @app.post("/auth/sessions/{session_id}/revoke", response_model=SessionResponse)
    def revoke_own_session(
        session_id: str,
        request: Request,
        ctx: AuthContext = Depends(require_authenticated_user),
    ) -> SessionResponse:
        if ctx.user_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="static API keys do not support session revocation",
            )
        service: AuthService = request.app.state.auth_service
        try:
            revoked = service.revoke_session_by_id(session_id, actor=ctx, reason="revoked_by_user")
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        return _to_session_response(revoked)

    @app.get("/auth/api-keys", response_model=list[ApiKeyResponse])
    def list_own_api_keys(
        request: Request,
        ctx: AuthContext = Depends(
            require_permission(Permission.API_KEYS_READ_SELF, require_authenticated=True)
        ),
    ) -> list[ApiKeyResponse]:
        if ctx.user_id is None:
            return []
        service: AuthService = request.app.state.auth_service
        return [_to_api_key_response(k) for k in service.list_api_keys(user_id=ctx.user_id)]

    @app.get("/runs", response_model=list[RunManifest])
    def list_runs(
        request: Request,
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        ctx: AuthContext = Depends(require_permission(Permission.RUNS_READ)),
    ) -> list[RunManifest]:
        runs = request.app.state.repository.scoped_to(ctx.camera_scope).list_runs(limit=limit, offset=offset)
        manifests = []
        for stored in runs:
            manifest = stored.manifest
            if "://" in manifest.video_path:
                source = relative_display_path(manifest.video_path)
            elif request.app.state.settings.privacy_locked:
                source = "recording://withheld"
            else:
                source = manifest.video_path
            error = _REDACTED_RUN_ERROR if manifest.error is not None else None
            manifests.append(manifest.model_copy(update={"video_path": source, "error": error}))
        return manifests

    @app.post("/runs", response_model=RunManifest, status_code=status.HTTP_201_CREATED)
    def create_run(
        manifest: RunManifest,
        request: Request,
        ctx: AuthContext = Depends(require_permission(Permission.RUNS_WRITE)),
    ) -> RunManifest:
        settings_value: Settings = request.app.state.settings
        if settings_value.privacy_locked:
            raise HTTPException(403, "run registration is disabled pending media approval")
        output_root = settings_value.output_dir.resolve()
        target = (output_root / manifest.run_id).resolve()
        if (
            target == output_root or not target.is_relative_to(output_root)
            or settings_value.is_raw_upload_path(target)
        ):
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
        if ctx.is_authenticated:
            request.app.state.auth_service.record_audit_event(
                actor=ctx,
                action="pipeline.run_registered",
                outcome="success",
                target_type="run",
                target_id=manifest.run_id,
                metadata={"camera_id": manifest.camera_id},
                fail_closed=False,
            )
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
        ctx: AuthContext = Depends(require_permission(Permission.EVENTS_READ)),
    ) -> EventListResponse:
        items, total = request.app.state.repository.scoped_to(ctx.camera_scope).list_events(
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
        items = [redact_event_for_context(item, ctx) for item in items]
        return EventListResponse(items=items, total=total, limit=limit, offset=offset)

    @app.get("/events/{event_id}", response_model=Event)
    def get_event(
        event_id: str,
        request: Request,
        ctx: AuthContext = Depends(require_permission(Permission.EVENTS_READ)),
    ) -> Event:
        event = request.app.state.repository.scoped_to(ctx.camera_scope).get_event(event_id)
        if event is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"event not found: {event_id}",
            )
        return redact_event_for_context(event, ctx)

    @app.get("/events/{event_id}/audit", response_model=list[AuditEntry])
    def list_audit(
        event_id: str,
        request: Request,
        ctx: AuthContext = Depends(require_permission(Permission.EVENTS_READ)),
    ) -> list[AuditEntry]:
        try:
            entries = request.app.state.repository.scoped_to(ctx.camera_scope).list_audit(event_id)
        except EventNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        return [redact_audit_for_context(entry, ctx) for entry in entries]

    @app.patch("/events/{event_id}/review", response_model=ReviewResponse)
    def review_event(
        event_id: str,
        body: ReviewRequest,
        request: Request,
        ctx: AuthContext = Depends(require_permission(Permission.EVENTS_REVIEW)),
    ) -> ReviewResponse:
        repo: Repository = request.app.state.repository.scoped_to(ctx.camera_scope)
        auth_service: AuthService = request.app.state.auth_service
        shared_db = ctx.is_authenticated and auth_service._database is repo.database

        def _audit_hook(session: Session) -> None:
            add_security_audit_in_session(
                session,
                actor_user_id=ctx.user_id,
                actor_label=ctx.actor_label,
                action="event.reviewed",
                outcome="success",
                target_type="event",
                target_id=event_id,
                request_id=ctx.request_id,
                source_ip=ctx.source_ip,
                metadata={"review_status": body.review_status.value},
            )

        try:
            event, audit = repo.review_event(
                event_id,
                body.review_status,
                note=body.note,
                dismissal_reason=body.dismissal_reason,
                actor=ctx.actor_label,
                session_hook=_audit_hook if shared_db else None,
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
        if ctx.is_authenticated and not shared_db:
            auth_service.record_audit_event(
                actor=ctx,
                action="event.reviewed",
                outcome="success",
                target_type="event",
                target_id=event_id,
                metadata={"review_status": body.review_status.value},
                fail_closed=False,
            )
        return ReviewResponse(
            event=redact_event_for_context(event, ctx),
            audit=redact_audit_for_context(audit, ctx),
        )

    @app.get("/clips/{clip_id}")
    def get_clip(
        clip_id: str,
        request: Request,
        ctx: AuthContext = Depends(require_permission(Permission.EVENTS_READ)),
    ) -> Response:
        if request.app.state.settings.privacy_locked:
            raise HTTPException(404, "clip unavailable pending provenance review")
        clip = request.app.state.repository.scoped_to(ctx.camera_scope).get_clip(clip_id)
        if clip is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"clip not found: {clip_id}",
            )
        try:
            raw_root = validate_unnormalized_root(clip.output_dir)
            parts = validate_relative_evidence_path(clip.path)
            candidate = raw_root.joinpath(*parts)
            if request.app.state.settings.is_raw_upload_path(candidate):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"clip file not found: {clip_id}",
                )
            fd, info = open_confined_regular_file(raw_root, parts, reject_empty=True)
        except (OSError, UnsafeEvidencePathError):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"clip file not found: {clip_id}",
            ) from None
        return PrivateMediaResponse.from_fd(
            fd,
            info,
            "video/mp4",
            headers=API_PRIVATE_MEDIA_HEADERS,
        )

    @app.post("/retention/purge", response_model=PurgeResponse)
    def purge_retention(
        body: PurgeRequest,
        request: Request,
        ctx: AuthContext = Depends(require_permission(Permission.RETENTION_PURGE)),
    ) -> PurgeResponse:
        repo: Repository = request.app.state.repository
        auth_service: AuthService = request.app.state.auth_service
        audit_required = ctx.is_authenticated and not body.dry_run
        if audit_required and auth_service._database is not repo.database:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="retention purge requires shared operational and security-audit database",
            )
        if audit_required and auth_service.read_only:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="security audit log is read-only; refusing retention purge",
            )

        def _audit_hook(session: Session) -> None:
            add_security_audit_in_session(
                session,
                actor_user_id=ctx.user_id,
                actor_label=ctx.actor_label,
                action="admin.retention_purge",
                outcome="success",
                target_type="repository",
                target_id="events",
                request_id=ctx.request_id,
                source_ip=ctx.source_ip,
                metadata={"older_than_days": body.older_than_days},
            )

        try:
            result = repo.purge(
                body.older_than_days,
                dry_run=body.dry_run,
                actor=ctx.actor_label,
                session_hook=_audit_hook if audit_required else None,
            )
        except SecurityAuditError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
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
        _: AuthContext = Depends(require_permission(Permission.TELEMETRY_WRITE)),
    ) -> MachineStateRecord:
        return request.app.state.repository.save_machine_state(record)

    @app.get("/telemetry/machine-states", response_model=MachineTelemetryListResponse)
    def list_machine_states(
        request: Request,
        workstation_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        _: AuthContext = Depends(require_permission(Permission.TELEMETRY_READ)),
    ) -> MachineTelemetryListResponse:
        items = request.app.state.repository.list_machine_states(
            workstation_id=workstation_id,
            limit=limit,
        )
        return MachineTelemetryListResponse(items=items)

    # ------------------------------------------------------------------
    # Administrative user, role, session, API key, and security audit API
    # All /admin/* endpoints strictly require real authenticated Admin.
    # ------------------------------------------------------------------

    @app.get("/admin/users", response_model=list[UserResponse])
    def admin_list_users(
        request: Request,
        limit: int = Query(default=200, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        _: AuthContext = Depends(
            require_permission(Permission.USERS_READ, require_authenticated=True)
        ),
    ) -> list[UserResponse]:
        service: AuthService = request.app.state.auth_service
        return [_to_user_response(u) for u in service.list_users(limit=limit, offset=offset)]

    @app.post("/admin/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
    def admin_create_user(
        body: CreateUserRequest,
        request: Request,
        ctx: AuthContext = Depends(
            require_permission(Permission.USERS_WRITE, require_authenticated=True)
        ),
    ) -> UserResponse:
        service: AuthService = request.app.state.auth_service
        try:
            user = service.create_user(
                username=body.username,
                password=body.password,
                display_name=body.display_name,
                email=body.email,
                role=body.role,
                is_active=body.is_active,
                actor=ctx,
            )
        except DuplicateUserError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except (PasswordPolicyError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return _to_user_response(user)

    @app.get("/admin/users/{user_id}", response_model=UserResponse)
    def admin_get_user(
        user_id: str,
        request: Request,
        _: AuthContext = Depends(
            require_permission(Permission.USERS_READ, require_authenticated=True)
        ),
    ) -> UserResponse:
        service: AuthService = request.app.state.auth_service
        user = service.get_user(user_id)
        if user is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="user not found")
        return _to_user_response(user)

    @app.put("/admin/users/{user_id}/camera-grants", response_model=CameraGrantsRequest)
    def admin_set_camera_grants(
        user_id: str,
        body: CameraGrantsRequest,
        request: Request,
        ctx: AuthContext = Depends(
            require_permission(Permission.USERS_WRITE, require_authenticated=True)
        ),
    ) -> CameraGrantsRequest:
        service: AuthService = request.app.state.auth_service
        try:
            cameras = service.set_camera_grants(user_id, body.cameras, actor=ctx)
        except UserNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except AuthConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return CameraGrantsRequest(cameras=sorted(cameras))

    @app.patch("/admin/users/{user_id}/role", response_model=UserResponse)
    def admin_change_role(
        user_id: str,
        body: UpdateRoleRequest,
        request: Request,
        ctx: AuthContext = Depends(
            require_permission(Permission.USERS_WRITE, require_authenticated=True)
        ),
    ) -> UserResponse:
        service: AuthService = request.app.state.auth_service
        try:
            updated = service.change_user_role(user_id, new_role=body.role, actor=ctx)
        except UserNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (AuthConflictError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return _to_user_response(updated)

    @app.post("/admin/users/{user_id}/disable", response_model=UserResponse)
    def admin_disable_user(
        user_id: str,
        request: Request,
        ctx: AuthContext = Depends(
            require_permission(Permission.USERS_WRITE, require_authenticated=True)
        ),
    ) -> UserResponse:
        service: AuthService = request.app.state.auth_service
        try:
            updated = service.set_user_active(user_id, is_active=False, actor=ctx)
        except UserNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (AuthConflictError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return _to_user_response(updated)

    @app.post("/admin/users/{user_id}/enable", response_model=UserResponse)
    def admin_enable_user(
        user_id: str,
        request: Request,
        ctx: AuthContext = Depends(
            require_permission(Permission.USERS_WRITE, require_authenticated=True)
        ),
    ) -> UserResponse:
        service: AuthService = request.app.state.auth_service
        try:
            updated = service.set_user_active(user_id, is_active=True, actor=ctx)
        except UserNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except AuthConflictError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return _to_user_response(updated)

    @app.post("/admin/users/{user_id}/password", response_model=UserResponse)
    def admin_reset_password(
        user_id: str,
        body: AdminResetPasswordRequest,
        request: Request,
        ctx: AuthContext = Depends(
            require_permission(Permission.USERS_WRITE, require_authenticated=True)
        ),
    ) -> UserResponse:
        service: AuthService = request.app.state.auth_service
        try:
            updated = service.change_password(
                user_id,
                new_password=body.new_password,
                actor=ctx,
            )
        except UserNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (PasswordPolicyError, AuthenticationError, AuthConflictError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return _to_user_response(updated)

    @app.get("/admin/sessions", response_model=list[SessionResponse])
    def admin_list_sessions(
        request: Request,
        user_id: str | None = Query(default=None),
        include_revoked: bool = Query(default=False),
        limit: int = Query(default=200, ge=1, le=500),
        _: AuthContext = Depends(
            require_permission(Permission.SESSIONS_MANAGE, require_authenticated=True)
        ),
    ) -> list[SessionResponse]:
        service: AuthService = request.app.state.auth_service
        return [
            _to_session_response(s)
            for s in service.list_sessions(
                user_id=user_id,
                include_revoked=include_revoked,
                limit=limit,
            )
        ]

    @app.post("/admin/sessions/{session_id}/revoke", response_model=SessionResponse)
    def admin_revoke_session(
        session_id: str,
        request: Request,
        ctx: AuthContext = Depends(
            require_permission(Permission.SESSIONS_MANAGE, require_authenticated=True)
        ),
    ) -> SessionResponse:
        service: AuthService = request.app.state.auth_service
        try:
            revoked = service.revoke_session_by_id(session_id, actor=ctx, reason="revoked_by_admin")
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return _to_session_response(revoked)

    @app.get("/admin/api-keys", response_model=list[ApiKeyResponse])
    def admin_list_api_keys(
        request: Request,
        user_id: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=500),
        _: AuthContext = Depends(
            require_permission(Permission.API_KEYS_MANAGE, require_authenticated=True)
        ),
    ) -> list[ApiKeyResponse]:
        service: AuthService = request.app.state.auth_service
        return [_to_api_key_response(k) for k in service.list_api_keys(user_id=user_id, limit=limit)]

    @app.post(
        "/admin/users/{user_id}/api-keys",
        response_model=CreateApiKeyResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def admin_create_api_key(
        user_id: str,
        body: CreateApiKeyRequest,
        request: Request,
        ctx: AuthContext = Depends(
            require_permission(Permission.API_KEYS_MANAGE, require_authenticated=True)
        ),
    ) -> CreateApiKeyResponse:
        service: AuthService = request.app.state.auth_service
        try:
            rec, raw_key = service.create_api_key(
                user_id=user_id,
                name=body.name,
                actor=ctx,
                expires_in_days=body.expires_in_days,
                scopes=body.scopes,
            )
        except UserNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (AuthConflictError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return CreateApiKeyResponse(api_key=_to_api_key_response(rec), raw_key=raw_key)

    @app.post("/admin/api-keys/{key_id}/revoke", response_model=ApiKeyResponse)
    def admin_revoke_api_key(
        key_id: str,
        request: Request,
        ctx: AuthContext = Depends(
            require_permission(Permission.API_KEYS_MANAGE, require_authenticated=True)
        ),
    ) -> ApiKeyResponse:
        service: AuthService = request.app.state.auth_service
        try:
            revoked = service.revoke_api_key(key_id, actor=ctx)
        except ApiKeyNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return _to_api_key_response(revoked)

    @app.get("/admin/audit-security", response_model=list[SecurityAuditResponse])
    def admin_list_security_audit(
        request: Request,
        action: str | None = Query(default=None),
        actor_user_id: str | None = Query(default=None),
        outcome: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        _: AuthContext = Depends(
            require_permission(Permission.AUDIT_SECURITY_READ, require_authenticated=True)
        ),
    ) -> list[SecurityAuditResponse]:
        if outcome is not None and outcome not in {"success", "denied", "failure"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="outcome must be 'success', 'denied', or 'failure'",
            )
        service: AuthService = request.app.state.auth_service
        entries = service.audit.list_events(
            limit=limit,
            offset=offset,
            action=action,
            actor_user_id=actor_user_id,
            outcome=outcome,  # type: ignore[arg-type]
        )
        return [_to_security_audit_response(item) for item in entries]

    return app
