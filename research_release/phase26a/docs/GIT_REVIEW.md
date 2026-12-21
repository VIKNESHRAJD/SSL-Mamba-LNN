# Local integration (Mac)

1. Download the ZIP; extract it into a new review directory, not on top of a repository.
2. In the extracted research_release/phase26a folder, run python3 verify_snapshot.py. Inspect all files and review status, especially exclusions.
3. In the existing repository, run git status, git remote -v, git fetch origin. If there are local modifications or untracked files, leave them alone. Check GitHub repository visibility yourself.
4. Use a new worktree at origin/main and a new branch; copy only research_release/phase26a into it. Do not copy data, weights, logs, ZIPs or credentials. If that folder already exists, stop and compare; do not overwrite.
5. Inspect git status and git diff --cached after staging exactly research_release/phase26a. Commit/push only after explicit manual review. Merge via a reviewed pull request. Do not force-push, reset, or delete the original worktree.

The existing repository README and gitignore are not replaced. The snapshot's local ignore rules are a secondary safeguard, not a substitute for reviewing tracked files. Exclude private data even in private repositories.
