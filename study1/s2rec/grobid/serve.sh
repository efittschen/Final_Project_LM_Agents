#!/bin/bash
# GROBID 0.7.2 as a web service with our pdfalto (s2rec itself uses batch mode, see __init__.py).
#   s2rec/grobid/serve.sh grobid-0.7.2.sif [port]
set -e
sif=$1; port=${2:-8070}
here=$(cd "$(dirname "$0")" && pwd)
cfg=$(mktemp -d)/grobid.yaml
apptainer exec "$sif" cat /opt/grobid/grobid-home/config/grobid.yaml \
  | sed -E "/applicationConnectors:/,/port:/ s/port: [0-9]+/port: $port/; /adminConnectors:/,/port:/ s/port: [0-9]+/port: $((port + 1))/" > "$cfg"
export JAVA_OPTS="-Xmx${GROBID_HEAP:-2500m}"   # the JVM otherwise sizes its heap from the whole node
exec apptainer exec --writable-tmpfs --pwd /opt/grobid --bind "$cfg:/opt/grobid/grobid-home/config/grobid.yaml" \
  --bind "$here/pdfalto:/opt/grobid/grobid-home/pdfalto/lin-64/pdfalto" "$sif" ./grobid-service/bin/grobid-service
