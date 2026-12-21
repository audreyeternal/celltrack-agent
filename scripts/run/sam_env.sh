# Local SAM2 service endpoint(s) used by the repair recipes.
# Override HARNESS_SAM_URL with a comma-separated list for multi-GPU serving, e.g.:
#   export HARNESS_SAM_URL=http://127.0.0.1:8771,http://127.0.0.1:8772
export HARNESS_SAM_URL="${HARNESS_SAM_URL:-http://127.0.0.1:8771}"
