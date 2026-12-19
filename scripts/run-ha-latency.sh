#!/usr/bin/env bash
# Run from the checkout on a workstation with SSH access to both hosts.
set -euo pipefail
umask 077
: "${PI_SSH:?SSH destination for Pi}"
: "${HA_SSH:?SSH destination for HA terminal app}"
: "${PI_IP:?LAN IPv4 address reachable from Home Assistant}"
: "${CAMERA:?Home Assistant camera entity}"
: "${PI_REPO:?Absolute Pi path to checkout with .venv and Accuracy model}"
samples=${SAMPLES:-30}
interval=${INTERVAL:-1}
[[ $PI_IP =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ && $CAMERA =~ ^camera\.[a-z0-9_]+$ &&
   $PI_REPO =~ ^/[A-Za-z0-9_./-]+$ && $samples =~ ^[0-9]+$ &&
   $interval =~ ^[0-9]+([.][0-9]+)?$ && $HA_SSH != -* && $PI_SSH != -* ]] ||
    { echo "Invalid probe settings" >&2; exit 2; }
base=$(cd "$(dirname "$0")" && pwd)
pi=(ssh -T -o BatchMode=yes -o ConnectTimeout=8)
ha=("${pi[@]}")
if [[ -n ${HA_KEY:-} ]]; then ha+=(-o IdentitiesOnly=yes -i "$HA_KEY"); fi
pi+=("$PI_SSH")
ha+=("$HA_SSH")
tmp=$(mktemp -d)
pi_dir=
ha_dir=
cleanup() {
    if [[ $pi_dir =~ ^/tmp/ha-probe\.[a-zA-Z0-9]+$ ]]; then
        "${pi[@]}" "cd $pi_dir && rm ca.pem worker.pem worker.key pi_latency_worker.py && cd /tmp && rmdir $pi_dir" || echo "Check Pi temporary folder $pi_dir" >&2
    fi
    if [[ $ha_dir =~ ^/tmp/ha-probe\.[a-zA-Z0-9]+$ ]]; then
        "${ha[@]}" "cd $ha_dir && rm ca.pem client.pem client.key websockets.zip ha_latency.py && cd /tmp && rmdir $ha_dir" || echo "Check HA temporary folder $ha_dir" >&2
    fi
    (cd "$tmp" && for file in ca.key ca.pem ca.srl worker.csr worker.pem worker.key client.csr client.pem client.key ext port websockets.zip; do
        if [[ -f $file ]]; then rm -- "$file"; fi
    done)
    rmdir "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$tmp"
python - <<'PY'
from importlib.metadata import distribution
from zipfile import ZipFile, ZIP_DEFLATED

package = distribution("websockets")
if not package.version.startswith("15."):
    raise SystemExit("Use websockets 15 from the locked development environment")
with ZipFile("websockets.zip", "w", ZIP_DEFLATED) as out:
    for file in package.files:
        if file.parts[0] == "websockets" and file.suffix == ".py":
            out.write(package.locate_file(file), file)
        elif file.name == "LICENSE":
            out.write(package.locate_file(file), "websockets-LICENSE")
PY
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 1 \
    -subj /CN=temporary-probe-ca -addext basicConstraints=critical,CA:TRUE \
    -addext keyUsage=critical,keyCertSign,cRLSign -keyout ca.key -out ca.pem >&2
for role in worker client; do
    openssl req -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
        -subj "/CN=$role" -keyout "$role.key" -out "$role.csr" >&2
    echo 'basicConstraints=critical,CA:FALSE' >ext
    if [[ $role == worker ]]; then
        echo "subjectAltName=IP:$PI_IP" >>ext
        echo 'extendedKeyUsage=serverAuth' >>ext
    else
        echo 'extendedKeyUsage=clientAuth' >>ext
    fi
    openssl x509 -req -in "$role.csr" -CA ca.pem -CAkey ca.key -CAcreateserial \
        -days 1 -extfile ext -out "$role.pem" >&2
done
pi_dir=$("${pi[@]}" 'mktemp -d /tmp/ha-probe.XXXXXXXX')
ha_dir=$("${ha[@]}" 'mktemp -d /tmp/ha-probe.XXXXXXXX')
[[ $pi_dir =~ ^/tmp/ha-probe\.[a-zA-Z0-9]+$ && $ha_dir =~ ^/tmp/ha-probe\.[a-zA-Z0-9]+$ ]] || exit 1
export COPYFILE_DISABLE=1
# Keep macOS file metadata out of archives sent to Linux systems.
if [[ $(uname -s) == Darwin ]]; then export COPY_EXTENDED_ATTRIBUTES_DISABLE=1; fi
tar cf - ca.pem worker.pem worker.key -C "$base" pi_latency_worker.py |
    "${pi[@]}" "cd $pi_dir && tar xf -"
tar cf - ca.pem client.pem client.key websockets.zip -C "$base" ha_latency.py |
    "${ha[@]}" "cd $ha_dir && tar xf -"
"${pi[@]}" "cd $PI_REPO && PYTHONPATH=scripts .venv/bin/python $pi_dir/pi_latency_worker.py --listen $PI_IP --tls-dir $pi_dir" >port </dev/null &
worker=$!
for _ in {1..150}; do
    if [[ -s port ]] || ! kill -0 "$worker" 2>/dev/null; then break; fi
    sleep 0.2
done
port=$(cat port)
[[ $port =~ ^[0-9]+$ ]] || { echo "Worker failed to start" >&2; exit 1; }
"${ha[@]}" "cd $ha_dir && PYTHONPATH=websockets.zip python3 ha_latency.py --worker $PI_IP --port $port --camera $CAMERA --tls-dir . --samples $samples --interval $interval"
wait "$worker"
