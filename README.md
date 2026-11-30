# KAI Engineering Setup

> **Implementation status (M1.3):** this repository now contains `app.py`, the
> eight-page callable navigation following the `AGENTS.md` sitemap order and
> names (page titles remain a proposal pending product-owner confirmation),
> operational page shells, and a deterministic Mock Data layer used by Overview
> and Events & Review. The setup bundle described below still only prepares the
> engineering environment.

The setup bundle prepares the **engineering environment and agent instructions only**. It does not create FastAPI services, database infrastructure, or the event engine; application code such as `app.py` and the dashboard pages is maintained in this repository after setup.

## Target

`~/projects/KAI-Project`

## Install on Fedora

1. Extract the contents of this archive directly into the empty `~/projects/KAI-Project` directory.
2. Open a terminal in that directory.
3. Run:

   ```bash
   bash setup_kai.sh
   ```

The setup script checks the target path, uses a project-local `.venv`, installs only Streamlit, Pandas, Plotly, and Pytest, then runs the official project-scoped command `streamlit skills --yes`. It generates `requirements.txt` from the exact versions that were installed and verified.

The official Streamlit skill directories are installed as symlinks by Streamlit and are added individually to `.gitignore`. The custom KAI skills remain normal project files and are not ignored.

## After setup

Restart Pi from the project root or run `/reload` if supported by your running Pi session. Pi may ask you to trust the project before loading project-local instructions and skills; review the project contents and approve only if you trust them.

Useful explicit Pi skill commands:

```text
/skill:developing-with-streamlit
/skill:kai-industrial-dashboard-ux
/skill:kai-python-engineering
/skill:kai-testing-quality
```

The exact Streamlit skill bundle may contain supporting files or linked skill resources in addition to the top-level `developing-with-streamlit` skill. The setup script reports what the installed Streamlit version actually created.

## Safety and scope

- No global Pi settings or global skills are modified.
- The global `find-skills` skill is only checksummed before and after setup; it is not edited.
- No `sudo` or system-wide pip installation is used.
- Git is not initialized automatically.
- Existing project files are not overwritten by the setup script.
