"""Production authentication configuration validation (H-05).

These tests document the fail-closed defaults for deployment profiles, secrets,
and legacy shared-password compatibility.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from lumen.config import Settings

SECRET = "config-hardening-signing-secret-at-least-32-chars"


def _base(tmp_path: Path, **overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "demo_mode": "normal",
        "database_url": f"sqlite:///{(tmp_path / 'op.db').as_posix()}",
        "output_dir": tmp_path / "outputs",
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize(
    "bad_secret",
    [
        "",
        "   ",
        "too-short-secret",
        "changeme-changeme-changeme-changeme-changeme",
        "replace-with-a-long-random-secret-value",
        "your-secret-your-secret-your-secret",
        "default-secret-default-secret-default-secret",
        "passwordpasswordpasswordpasswordpassword",
    ],
)
def test_unsafe_auth_secrets_fail_closed(tmp_path: Path, bad_secret: str) -> None:
    with pytest.raises(ValidationError, match="LUMEN_AUTH_SECRET"):
        Settings(**_base(tmp_path, auth_secret=bad_secret))  # type: ignore[arg-type]


def test_auth_enabled_without_secret_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="LUMEN_AUTH_SECRET"):
        Settings(**_base(tmp_path, auth_enabled=True))  # type: ignore[arg-type]


@pytest.mark.parametrize("profile", ["production", "container"])
@pytest.mark.parametrize("auth_enabled", [None, False])
def test_production_profiles_require_explicit_rbac(
    tmp_path: Path, profile: str, auth_enabled: bool | None
) -> None:
    with pytest.raises(ValidationError, match="LUMEN_AUTH_ENABLED=1"):
        Settings(**_base(tmp_path, deployment_profile=profile, auth_enabled=auth_enabled))  # type: ignore[arg-type]


@pytest.mark.parametrize("profile", ["production", "container"])
def test_production_profiles_accept_complete_rbac(tmp_path: Path, profile: str) -> None:
    settings = Settings(
        **_base(
            tmp_path,
            deployment_profile=profile,
            auth_enabled=True,
            auth_secret=SECRET,
            require_api_auth=True,
        )  # type: ignore[arg-type]
    )
    assert settings.auth_startup_required is True
    assert settings.local_unauthenticated_api_allowed is False


@pytest.mark.parametrize("profile", ["production", "container"])
def test_production_profiles_reject_legacy_shared_password(
    tmp_path: Path, profile: str
) -> None:
    with pytest.raises(ValidationError, match="LUMEN_DASHBOARD_PASSWORD"):
        Settings(
            **_base(
                tmp_path,
                deployment_profile=profile,
                auth_enabled=True,
                auth_secret=SECRET,
                dashboard_password="legacy-shared-password",
            )  # type: ignore[arg-type]
        )


def test_local_profile_preserves_legacy_shared_password_compatibility(tmp_path: Path) -> None:
    settings = Settings(**_base(tmp_path, dashboard_password="legacy-shared-password"))  # type: ignore[arg-type]
    assert settings.deployment_profile == "local"
    assert settings.auth_startup_required is False


def test_local_profile_allows_legacy_password_alongside_rbac_but_rbac_wins(
    tmp_path: Path,
) -> None:
    settings = Settings(
        **_base(
            tmp_path,
            auth_enabled=True,
            auth_secret=SECRET,
            dashboard_password="legacy-shared-password",
        )  # type: ignore[arg-type]
    )
    # User authentication is active, so the shared password is never the
    # authentication path. It remains only for explicit local compatibility.
    assert settings.auth_startup_required is True


def test_public_demo_does_not_require_production_rbac(tmp_path: Path) -> None:
    settings = Settings(
        demo_mode="public",
        demo_output_dir=tmp_path / "demo_public",
        database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        output_dir=tmp_path / "outputs",
        deployment_profile="production",
    )
    assert settings.is_public_demo is True
    assert settings.auth_startup_required is False


def test_local_api_opt_in_is_disabled_by_default(tmp_path: Path) -> None:
    settings = Settings(**_base(tmp_path))  # type: ignore[arg-type]
    assert settings.allow_insecure_local_api is False
    assert settings.local_unauthenticated_api_allowed is False
