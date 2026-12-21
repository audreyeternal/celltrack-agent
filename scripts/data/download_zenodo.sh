#!/usr/bin/env bash
# Download every file of a Zenodo record, check each against the record's md5, and unpack the zip archives.
#
#     download_zenodo.sh <record id> <out dir> [jobs]
#
# <out dir> gets record.json (the record as Zenodo's API gives it: title, licence, files, checksums), each file under
# its own name, and for every <name>.zip a folder <name>/ with its content. A file that is already there with the right
# md5 is not fetched again, and a partial file is resumed, so the script can be run again after a break.
# Prints one line per file: "ok <name>" or "FAILED <name>", and "done <ok>/<all>" at the end.
main() {
  set -u
  local record=$1 out=$2 jobs=${3:-3} here
  here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  mkdir -p "$out"; cd "$out" || return 1
  curl -sS -L --retry 5 --retry-delay 20 -A curl -o record.json "https://zenodo.org/api/records/$record" || return 1
  python3 -I -c '
import json, sys
for f in json.load(open("record.json"))["files"]:
    print(f["key"], f["checksum"].split(":", 1)[1], f["links"]["self"], sep="\t")
' > files.tsv || return 1

  one() {  # name md5 url
    local name=$1 md5=$2 url=$3 try
    for try in 1 2 3 4 5 6; do
      if [ -f "$name" ] && [ "$(md5sum < "$name" | cut -d' ' -f1)" = "$md5" ]; then
        case $name in
          *.zip)
            local dir=${name%.zip}
            if [ ! -f "$dir/.unpacked" ]; then
              rm -rf "$dir"; mkdir -p "$dir"
              # unzip refuses archives over 4 GB written without zip64 (macOS); unzip_wrapped.py reads those
              unzip -q -o "$name" -d "$dir" 2>/dev/null ||
                { rm -rf "$dir"; mkdir -p "$dir"; python3 -I "$here/unzip_wrapped.py" "$name" "$dir"; } ||
                { echo "FAILED $name (unzip)"; return 1; }
              touch "$dir/.unpacked"
            fi ;;
        esac
        echo "ok $name"; return 0
      fi
      curl -sS -L -C - --retry 5 --retry-delay 20 -A curl -o "$name" "$url" || sleep 30
    done
    echo "FAILED $name (md5 after 6 tries)"; return 1
  }

  local pids=() name md5 url
  while IFS=$'\t' read -r name md5 url; do
    one "$name" "$md5" "$url" &
    pids+=($!)
    while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do sleep 5; done
  done < files.tsv
  local ok=0 p
  for p in "${pids[@]}"; do wait "$p" && ok=$((ok + 1)); done
  echo "done $ok/${#pids[@]}"
  [ "$ok" = "${#pids[@]}" ]
}
main "$@"; exit $?
