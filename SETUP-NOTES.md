# Setup notes and verification boundary

This archive was generated outside the user's Fedora filesystem because `~/projects/KAI-Project` is not mounted in the assistant's execution environment.

The bundle contains authored, project-local files only. It does not contain a virtual environment, installed Python packages, official Streamlit skill symlinks, or a verified `requirements.txt`; those are generated on the target Fedora machine by `setup_kai.sh` so package versions and Streamlit skill contents match that machine's interpreter and installed Streamlit release.

The script intentionally:

- Requires the exact target project path.
- Uses only `.venv` for pip operations.
- Uses the official project-mode command `streamlit skills --yes` (never `--global`).
- Adds only actual top-level symlink paths created under `.agents/skills/` to `.gitignore`.
- Keeps custom KAI skills version-controllable.
- Does not modify global Pi settings or global skills.
- Does not initialize Git or create dashboard application code.
