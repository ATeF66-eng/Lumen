#!/usr/bin/env bash
set -Eeuo pipefail

EXPECTED_PROJECT="${HOME}/projects/KAI-Project"
PROJECT_ROOT="$(pwd -P)"

fail() {
  printf '\nERROR: %s\n' "$1" >&2
  exit 1
}

add_ignore_entry() {
  local entry="$1"
  touch .gitignore
  if ! grep -Fqx -- "$entry" .gitignore; then
    printf '%s\n' "$entry" >> .gitignore
  fi
}

if [[ "$PROJECT_ROOT" != "$EXPECTED_PROJECT" ]]; then
  fail "Run this script from ${EXPECTED_PROJECT}. Current directory: ${PROJECT_ROOT}"
fi

for required in AGENTS.md README.md .gitignore \
  .agents/skills/kai-industrial-dashboard-ux/SKILL.md \
  .agents/skills/kai-python-engineering/SKILL.md \
  .agents/skills/kai-testing-quality/SKILL.md; do
  [[ -f "$required" ]] || fail "Required setup file is missing: ${required}. Extract the complete setup archive into the project root first."
done

printf '%s\n' '== KAI Engineering Setup =='
printf 'Project: %s\n' "$PROJECT_ROOT"

# Preserve a checksum of the existing global find-skills skill. This script never writes to it.
GLOBAL_FIND_SKILLS="${HOME}/.agents/skills/find-skills/SKILL.md"
GLOBAL_FIND_SKILLS_SHA_BEFORE=""
if [[ -f "$GLOBAL_FIND_SKILLS" ]]; then
  GLOBAL_FIND_SKILLS_SHA_BEFORE="$(sha256sum "$GLOBAL_FIND_SKILLS" | awk '{print $1}')"
  printf 'Global find-skills: present (checksum recorded)\n'
else
  printf 'Global find-skills: not found at expected path; no global skill changes will be made\n'
fi

# Select a compatible Python interpreter without changing system Python.
PYTHON_BIN=""
if command -v python3.14 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.14)"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  fail "Neither python3.14 nor python3 is available. Install a supported Python interpreter first."
fi

PYTHON_VERSION="$($PYTHON_BIN -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"
PYTHON_MAJOR_MINOR="$($PYTHON_BIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 16) else 1)'; then
  fail "Python ${PYTHON_VERSION} is outside the supported setup range (3.11–3.15). No environment was created."
fi
printf 'Base Python: %s (%s)\n' "$PYTHON_BIN" "$PYTHON_VERSION"

if [[ -e .venv ]]; then
  [[ -x .venv/bin/python ]] || fail ".venv exists but has no executable .venv/bin/python. It was not deleted or replaced. Inspect it manually."
  if ! .venv/bin/python -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 16) else 1)'; then
    fail "Existing .venv uses an unsupported Python version. It was not modified or deleted."
  fi
  printf 'Reusing existing .venv: '
  .venv/bin/python --version
else
  printf '%s\n' 'Creating project-local .venv...'
  "$PYTHON_BIN" -m venv .venv
fi

VENV_PYTHON="${PROJECT_ROOT}/.venv/bin/python"
[[ -x "$VENV_PYTHON" ]] || fail "Virtual environment creation failed."

printf '\n%s\n' '== Installing direct dependencies into .venv =='
"$VENV_PYTHON" -m pip install --no-cache-dir streamlit pandas plotly pytest

printf '\n%s\n' '== Installing official Streamlit project skills =='
# Project mode is the default. Never pass --global.
STREAMLIT_SKILLS_OUTPUT="$(.venv/bin/streamlit skills --yes 2>&1)" || {
  printf '%s\n' "$STREAMLIT_SKILLS_OUTPUT" >&2
  fail "The official Streamlit skills command failed. Review the output above."
}
printf '%s\n' "$STREAMLIT_SKILLS_OUTPUT"

# Ignore only generated symlinks from the official Streamlit installer. Do not ignore .agents/skills/ broadly.
for generated_skill_root in .agents/skills .claude/skills; do
  if [[ -d "$generated_skill_root" ]]; then
    while IFS= read -r -d '' link_path; do
      relative_path="${link_path#./}"
      add_ignore_entry "$relative_path"
      printf 'Ignoring generated skill symlink only: %s\n' "$relative_path"
    done < <(find "$generated_skill_root" -mindepth 1 -maxdepth 1 -type l -print0)
  fi
done

if [[ ! -e .agents/skills/developing-with-streamlit/SKILL.md ]]; then
  fail "The Streamlit CLI completed but the expected developing-with-streamlit SKILL.md was not found under .agents/skills. Inspect the installer output and actual generated links above."
fi

# Ensure the baseline ignore rules remain present, even if .gitignore was pre-existing.
add_ignore_entry '.venv/'
add_ignore_entry '__pycache__/'
add_ignore_entry '*.py[cod]'
add_ignore_entry '.pytest_cache/'
add_ignore_entry '.coverage'
add_ignore_entry 'htmlcov/'
add_ignore_entry '.streamlit/secrets.toml'
add_ignore_entry '.env'
add_ignore_entry '.env.*'
add_ignore_entry '!.env.example'

printf '\n%s\n' '== Generate exact direct dependency pins =='
TEMP_REQUIREMENTS="$(mktemp "${PROJECT_ROOT}/.requirements.XXXXXX")"
KEEP_TEMP_REQUIREMENTS=0
cleanup() {
  if [[ -n "${TEMP_REQUIREMENTS:-}" && -f "$TEMP_REQUIREMENTS" && "$KEEP_TEMP_REQUIREMENTS" != "1" ]]; then
    rm -f "$TEMP_REQUIREMENTS"
  fi
}
trap cleanup EXIT
"$VENV_PYTHON" - "$TEMP_REQUIREMENTS" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

output = Path(sys.argv[1])
packages = ("streamlit", "pandas", "plotly", "pytest")
lines = [f"{name}=={version(name)}" for name in packages]
output.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
if [[ -e requirements.txt ]]; then
  if cmp -s "$TEMP_REQUIREMENTS" requirements.txt; then
    printf '%s\n' 'requirements.txt already matches installed versions; keeping it unchanged.'
    rm -f "$TEMP_REQUIREMENTS"
  else
    KEEP_TEMP_REQUIREMENTS=1
    fail "requirements.txt already exists and differs from the installed direct dependency versions. It was preserved; compare it with the generated candidate ${TEMP_REQUIREMENTS}."
  fi
else
  mv "$TEMP_REQUIREMENTS" requirements.txt
  printf '%s\n' 'Created requirements.txt from installed package metadata.'
fi

printf '\n%s\n' '== Verification =='
"$VENV_PYTHON" --version
"$VENV_PYTHON" -m pip check
"$VENV_PYTHON" - <<'PY'
from importlib.metadata import version
import streamlit
import pandas
import plotly
import pytest

for package in ("streamlit", "pandas", "plotly", "pytest"):
    print(f"{package}=={version(package)}")
print("All four direct dependency imports succeeded.")
print(f"Streamlit module: {streamlit.__file__}")
print(f"Pandas module: {pandas.__file__}")
print(f"Plotly module: {plotly.__file__}")
print(f"Pytest module: {pytest.__file__}")
PY

# Validate custom skill frontmatter without requiring an extra YAML dependency.
"$VENV_PYTHON" - <<'PY'
from pathlib import Path
import re

skill_files = [
    Path(".agents/skills/kai-industrial-dashboard-ux/SKILL.md"),
    Path(".agents/skills/kai-python-engineering/SKILL.md"),
    Path(".agents/skills/kai-testing-quality/SKILL.md"),
]
for path in skill_files:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise SystemExit(f"Missing YAML frontmatter: {path}")
    parts = text.split("---\n", 2)
    if len(parts) < 3:
        raise SystemExit(f"Malformed frontmatter delimiters: {path}")
    frontmatter = parts[1]
    name = re.search(r"(?m)^name:\s*([a-z0-9-]+)\s*$", frontmatter)
    description = re.search(r"(?m)^description:\s*\S.+$", frontmatter)
    if not name or not description:
        raise SystemExit(f"Frontmatter needs valid name and description: {path}")
    print(f"Valid skill frontmatter: {name.group(1)} ({path})")
PY

printf '\n%s\n' '== Official Streamlit skill links =='
if [[ -d .agents/skills ]]; then
  find .agents/skills -mindepth 1 -maxdepth 1 \( -type l -o -type d \) -printf '%y %p -> %l\n' | sort
fi

if [[ -f "$GLOBAL_FIND_SKILLS" && -n "$GLOBAL_FIND_SKILLS_SHA_BEFORE" ]]; then
  GLOBAL_FIND_SKILLS_SHA_AFTER="$(sha256sum "$GLOBAL_FIND_SKILLS" | awk '{print $1}')"
  [[ "$GLOBAL_FIND_SKILLS_SHA_BEFORE" == "$GLOBAL_FIND_SKILLS_SHA_AFTER" ]] || fail "Global find-skills checksum changed unexpectedly."
  printf '%s\n' 'Global find-skills checksum unchanged.'
fi

printf '\nPi version: '
if command -v pi >/dev/null 2>&1; then
  pi --version 2>&1 || true
else
  printf '%s\n' 'Pi CLI not found on PATH; skill discoverability must be checked from the local Pi installation.'
fi

printf '\n%s\n' 'Setup finished. Git was not initialized and the dashboard was not created.'
printf '%s\n' 'Restart Pi in this project or use /reload. If prompted, review and approve project trust before using project-local skills.'
