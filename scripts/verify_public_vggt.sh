#!/usr/bin/env bash
set -euo pipefail
checkpoint=${1:?Specify a local official VGGT-1B model.pt}
expected_size=5026874952
expected_digest=d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0
[[ $(stat -Lc %s "$checkpoint") == "$expected_size" ]]
printf '%s  %s\n' "$expected_digest" "$checkpoint" | sha256sum --check
