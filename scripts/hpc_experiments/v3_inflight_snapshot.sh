#!/usr/bin/env bash
# Record which v3 arm/seed jobs are still on the cluster, so the v3_ result figures can draw a
# pending arm as PENDING (queued or running) rather than as an arm that was never submitted.
#
# The figures must not need the cluster to render, so this writes a snapshot and they read it:
#   results/hpc_logs/v3_jobs/inflight.json
#     {"asof": <iso>,
#      "arms": {"<arm>": {"running": [seed, ...], "queued": [...], "failed": [...]}}}
#
# The join is (jobid -> state) against the per-arm ledgers results/hpc_logs/v3_jobs/<arm>.jobids,
# whose lines are "<jobid>\t<arm>\t<seed>". A job id the ledger does not know is ignored: it is
# not a v3 arm.
#
# squeue gives the live states; sacct gives the terminal ones, and "failed" is recorded because an
# arm whose only job FAILED must not be drawn as pending -- it is waiting on a person, not on the
# cluster. A job sacct no longer remembers is left out entirely; the run dir on disk says whether
# it produced anything.
#
# Usage:
#   scripts/hpc_experiments/v3_inflight_snapshot.sh          # query the cluster, write the snapshot
#   scripts/hpc_experiments/v3_inflight_snapshot.sh --print   # also print it
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -euo pipefail

REMOTE="${LADS_HPC_HOST}"
LAD_ROOT_LOCAL="${LADS_REPO}"
JOB_DIR="$LAD_ROOT_LOCAL/results/hpc_logs/v3_jobs"
OUT="$JOB_DIR/inflight.json"
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT

# Every job id the v3 ledgers know, so sacct is asked about those and nothing else.
IDS="$(cut -f1 "$JOB_DIR"/*.jobids | tr -d ' ' | paste -sd,)"

# squeue's own job states; anything else (COMPLETING, CANCELLED, ...) is not waiting on results.
timeout 150 ssh -o BatchMode=yes -o ConnectTimeout=25 "$REMOTE" \
    "squeue -u ${LADS_HPC_USER} -h -o '%i %T'; echo '--- sacct ---'; sacct -j '$IDS' -X -n -P -o JobID,State" \
    > "$TMP"
echo "cluster reports $(sed -n '/--- sacct ---/q;p' "$TMP" | grep -c .) queued/running job(s)" >&2

python3 - "$TMP" "$JOB_DIR" "$OUT" <<'PY'
import json, sys, datetime, pathlib

squeue_file, job_dir, out = sys.argv[1:4]
live, done = {}, {}
section = live
for line in pathlib.Path(squeue_file).read_text().splitlines():
    if line.startswith("--- sacct ---"):
        section = done
        continue
    parts = line.replace("|", " ").split()
    if len(parts) >= 2:
        # sacct prints array and step ids as 123_4 / 123.batch; the ledger holds plain ids
        section[parts[0].split(".")[0]] = parts[1].upper()

BUCKET = {"RUNNING": "running", "PENDING": "queued", "CONFIGURING": "queued",
          "REQUEUED": "queued", "RESIZING": "running", "SUSPENDED": "queued"}
# A job that ended without producing a run dir needs a person, not more waiting. TIMEOUT and
# OUT_OF_MEMORY are folded in with FAILED: all three mean the same thing to a figure.
TERMINAL = {"FAILED": "failed", "TIMEOUT": "failed", "OUT_OF_MEMORY": "failed",
            "NODE_FAIL": "failed", "CANCELLED": "failed", "PREEMPTED": "failed"}
# One job per (arm, seed): the ledger appends, so a seed resubmitted after a failure has both ids
# and only the last one says where it stands now.
latest = {}
for led in sorted(pathlib.Path(job_dir).glob("*.jobids")):
    for line in led.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            latest[(parts[1].strip(), parts[2].strip())] = parts[0].strip()

arms = {}
for (arm, seed), jid in sorted(latest.items()):
    if jid in live:
        b = BUCKET.get(live[jid])
    else:
        b = TERMINAL.get(done.get(jid, "").split()[0] if done.get(jid) else "")
    if b is None:
        continue
    arms.setdefault(arm, {"running": [], "queued": [], "failed": []})[b].append(int(seed))
for v in arms.values():
    for k in v:
        v[k] = sorted(set(v[k]))

snap = {"asof": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "arms": dict(sorted(arms.items()))}
pathlib.Path(out).write_text(json.dumps(snap, indent=2) + "\n")
n = sum(len(v["running"]) + len(v["queued"]) for v in arms.values())
nf = sum(len(v["failed"]) for v in arms.values())
print(f"wrote {out}: {n} job(s) in flight, {nf} failed, over {len(arms)} arm(s)", file=sys.stderr)
PY

if [ "${1:-}" = "--print" ]; then cat "$OUT"; fi
