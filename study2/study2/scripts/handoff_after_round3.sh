#!/usr/bin/env bash
# One-off: when the running driver logs round 3's validation of the readability/overlap
# drafts, stop it (by PID) and continue with the no-retry fill driver.
cd "$(dirname "$0")/.."
OLD=3785947
until [ "$(grep -c 'validate artifacts/variants_rq_draft.jsonl' artifacts/logs/fill_variants.log)" -ge 4 ]; do sleep 10; done
kill "$OLD"; while kill -0 "$OLD" 2>/dev/null; do sleep 2; done
echo "== $(date +%H:%M:%S) handoff: stopped $OLD after round 3; starting fill with fresh targets only" >> artifacts/logs/fill_variants.log
exec /weka/projects/dkhasha1/auzunog1/envs/study2/bin/python scripts/fill_variants.py --skip-initial >> artifacts/logs/fill_variants.log 2>&1
