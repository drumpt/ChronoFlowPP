# ChronoFlow — SIML07 native remote project

## Context
- Work directly on SIML07 in `/mnt/home2/tommy9773/projects/ChronoFlow`.
- User: Sunguk Jang, KAIST AI PhD. Prefer Korean and concise explanations; coding is primarily through conversation.
- Repository: https://github.com/drumpt/ChronoFlow.git; requested branch main.
- Setup main revision (2026-10-13): 93e5a9c88bf572ea3a17a9a7b16439b8d413cf97. Check live Git state before edits.
- Read README.md and CLAUDE.md, then relevant project docs. Preserve existing changes and explain verification results.
- Do not assume the old Vast.ai environment or old checkpoints still exist.

## Data and execution
- Archive: `/mnt/home2/tommy9773/incoming/chronoflow_datasets_20261012_b98488fd80ca/chronoflow_datasets_20261012.tar.gz`.
- Extracted data: `/mnt/home2/tommy9773/datasets/chronoflow_20261012/datasets`.
- Project `data/datasets` points there only after extraction and checksum validation succeed. Verify the link and adjacent extraction-verification.json before use.
- Keep research data out of Git and chat output. Inspect schema/counts and aggregate summaries when needed.
- Research dependencies have not yet been installed by this setup. Read environment.yaml and inspect existing environments before installation or execution.
- GPU training requires reading the SIML GPU usage-sheet rules, selecting permitted GPUs, and entering expected use before launch:
  https://docs.google.com/spreadsheets/d/14s5SQ_eQE1IK6EJrFIZIWhZHXUwR3VH6Tz7grFbJ2R4
- GPU availability alone is not authorization. Do not launch experiments just to test the connection.
- CPU SSH/file operations do not require a GPU allocation. Do not alter other users' jobs or system packages.
- SIML07 and SIML08 share this NAS home. Do not duplicate datasets between them unnecessarily.

## Continuity and credentials
- Record meaningful work, exact code revision, validation, outputs and next steps in `.local/WORKLOG.md`.
- Before ending, inspect uncommitted/unpushed work. Do not push without user authorization.
- GitHub credentials were not copied from the Mac. If authenticated fetch/push fails, the remote server needs its own authorized login; never insert a token into a Git URL.
- Codex login on this server is independent of the Mac. Never print auth files, passwords, tokens or private keys.
- AGENTS.md and .local/ are local setup notes excluded via .git/info/exclude, not changes to the research implementation.
