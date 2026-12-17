# CLAUDE.md

Shared project instructions live in **AGENTS.md** — read it first; it applies to Claude Code too.
Then read HANDOFF.md, PROJECT_SPEC.md, ARCHITECTURE.md.

Claude-specific notes:
- The user runs a `/studio` multi-agent framework. When active, the main session is Director; `.studio/plan.md` is a
  Director scratch plan (git-ignored). Anything important must also be written to HANDOFF.md / ARCHITECTURE.md /
  ROADMAP.md so Codex can resume without it.
- Commit messages and PR bodies: no Co-authored-by trailers and no "Generated with Claude Code" footers.
- This shell may lack macOS Camera / Screen Recording permission; ask the user to run live-capture checks from their
  own terminal and report the output.
