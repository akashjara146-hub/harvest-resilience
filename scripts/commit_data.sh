#!/usr/bin/env bash
# Commit regenerated site/data and push it. Usage: scripts/commit_data.sh "<message prefix>"
# Retries when another run pushed first. If the push still fails, the step fails so the run shows red
# (the old "|| true" hid that). On a conflict in a generated file, this run's freshly generated copy wins.
set -uo pipefail
git config user.name "pipeline bot"; git config user.email "bot@users.noreply.github.com"
git add site/data
if git diff --cached --quiet; then echo "No data changes to commit."; exit 0; fi
git commit -q -m "$1 $(date -u +%FT%TZ)"
for i in 1 2 3; do
  if git pull --rebase -X theirs -q && git push -q; then echo "Pushed generated data (attempt $i)."; exit 0; fi
  git rebase --abort 2>/dev/null   # leave a clean tree for the next attempt; fails harmlessly when no rebase is open
  echo "Push attempt $i failed; retrying in $((i * 15)) s"; sleep $((i * 15))
done
echo "::error::Could not push the generated data after 3 attempts. The site was deployed, but the repository does not have this run's data."
exit 1
