#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
snapshot=${1:?New snapshot in runs/deps/part3_code}
[[ "$snapshot" == "$project/runs/deps/part3_code/"* ]]
mkdir -p "$(dirname "$snapshot")"
mkdir "$snapshot"
mkdir "$snapshot/scripts"
for folder in baseline envs src runs models cache provenance; do
    ln -s "$project/$folder" "$snapshot/$folder"
done
for name in part2_job.sh part2_eval.py part2_re10k_budget.py part3_truck_job.sh \
    part3_sparse_base_job.sh part3_geoquery_job.sh part3_geometry.py part3_scene.py part3_geoquery.py; do
    cp "$project/scripts/$name" "$snapshot/scripts/"
done
(
    cd "$snapshot/scripts"
    sha256sum *.sh *.py > "$snapshot/SHA256SUMS"
)
chmod a-w "$snapshot/scripts/"* "$snapshot/SHA256SUMS"
sha256sum "$snapshot/SHA256SUMS"

cat > "$snapshot/launch.sh" <<'LAUNCH'
#!/usr/bin/env bash
set -euo pipefail
snapshot=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
(
    cd "$snapshot/scripts"
    sha256sum -c "$snapshot/SHA256SUMS"
)
exec bash "$snapshot/scripts/part3_truck_job.sh" "$snapshot/runs/${1##*/}" "$snapshot/runs/${2##*/}"
LAUNCH
chmod a-w "$snapshot/launch.sh"
