#!/usr/bin/env bash
# Preflight before a resident H3 render. Exit 0 = ok, 1 = skip.
# Floor 30 GiB: on 48 GB Mac staged peak is max(~26 GB TE, ~22 GB DiT), not sum.
set -euo pipefail
MIN_GIB="${1:-30}"
PORT_H3="${H3_PORT:-8097}"
PORT_SPLASH=8000

if lsof -nP -iTCP:"$PORT_H3" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "BLOCK: mlx-serve listening on $PORT_H3 — stop it first"
  exit 1
fi
if pgrep -f 'run_render.py' >/dev/null 2>&1; then
  echo "BLOCK: another run_render.py in progress"
  exit 1
fi
if [[ "${H3_PREFLIGHT_ALLOW_SPLASH:-}" != "1" ]]; then
  if lsof -nP -iTCP:"$PORT_SPLASH" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "BLOCK: Splash on $PORT_SPLASH (need headroom; Splash off for resident arms)"
    exit 1
  fi
fi

# Approximate free RAM (free + inactive pages), GiB
FREE_GIB=$(python3 - <<'PY'
import subprocess
page = 16384  # macOS default
out = subprocess.check_output(["vm_stat"], text=True)
pages = {}
for line in out.splitlines():
    if ":" not in line:
        continue
    k, v = line.split(":", 1)
    k = k.strip().lower().replace(" ", "_")
    v = v.strip().rstrip(".")
    if v.isdigit():
        pages[k] = int(v)
free = pages.get("pages_free", 0) + pages.get("pages_inactive", 0)
print(f"{free * page / (1024**3):.1f}")
PY
)
echo "approx_free_gib=$FREE_GIB (need >= $MIN_GIB; 48GB Mac staged peak max(TE,DiT) not sum)"
python3 -c "import sys; sys.exit(0 if float('$FREE_GIB') >= float('$MIN_GIB') else 1)" || {
  echo "BLOCK: insufficient free memory"
  exit 1
}
exit 0