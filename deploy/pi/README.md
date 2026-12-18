# Raspberry Pi deployment

Installs the server, capture agent, and Cloudflare tunnel on a Raspberry Pi 5
running 64-bit Raspberry Pi OS Lite. A separate workstation builds the web app,
keeps the clip archive, and trains. The units assume a `bunnycam` system user
and a checkout at `/opt/bunny-tracker`.

| File | Installed as |
|---|---|
| `bunnycam-*.service` | `/etc/systemd/system/` |
| `bunnycam.env` | read in place by the server and agent units |
| `bunnycam.tmpfiles` | `/etc/tmpfiles.d/bunnycam.conf` |
| `journald-bunnycam.conf` | `/etc/systemd/journald.conf.d/bunnycam.conf` |
| `cloudflared-config.example.yml` | `/etc/cloudflared/config.yml`, edited |
| `model_bundle.py` | run on the workstation and the Pi |
| `pull-data.sh` | run on the workstation |

Run commands one at a time. A `sudo` prompt or `curl | sh` swallows pasted
lines after it.

## 1. Base system

Flash Raspberry Pi OS Lite (64-bit) with hostname, user, Wi-Fi, and SSH set in
the imager, and give the Pi a DHCP reservation.

```bash
uname -m    # must print aarch64
sudo apt update && sudo apt install -y ffmpeg git curl v4l-utils rsync
sudo useradd --system --create-home --home-dir /var/lib/bunnycam \
    --user-group --shell /usr/sbin/nologin --groups video bunnycam
sudo git clone https://github.com/JoeyPatricio/Bunny-Tracker.git /opt/bunny-tracker
sudo chown -R bunnycam:bunnycam /opt/bunny-tracker
```

Install cloudflared from Cloudflare's package repository:

```bash
sudo mkdir -p --mode=0755 /usr/share/keyrings
curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg | sudo tee /usr/share/keyrings/cloudflare-main.gpg >/dev/null
echo 'deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared any main' | sudo tee /etc/apt/sources.list.d/cloudflared.list
sudo apt update && sudo apt install -y cloudflared
```

## 2. Server runtime and agent build

Use uv's Python, not the OS `python3`, because the lock has no cp311 wheels.

```bash
sudo -u bunnycam -H sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
cd /opt/bunny-tracker/server
sudo -u bunnycam -H /var/lib/bunnycam/.local/bin/uv sync --frozen --python 3.14
sudo -u bunnycam .venv/bin/python -c "import onnxruntime; print(onnxruntime.get_available_providers())"
```

The last line must list `CPUExecutionProvider`. Don't delete
`/var/lib/bunnycam/.local/share/uv/python/`, since the venv links to it.

```bash
sudo apt install -y cmake g++ libssl-dev nlohmann-json3-dev catch2 unzip
cd /opt/bunny-tracker/agent
sudo -u bunnycam -H scripts/fetch-onnxruntime.sh
sudo -u bunnycam -H cmake --preset default
sudo -u bunnycam -H cmake --build --preset default -j4
sudo -u bunnycam -H ctest --preset default
```

Every test must pass.

## 3. Camera

```bash
ls -l /dev/v4l/by-id/
ffmpeg -hide_banner -f v4l2 -list_formats all -i /dev/v4l/by-id/<camera>-video-index0
```

The second command should list `mjpeg` at `1280x720`. Use the `video-index0`
by-id path for `CAMERA_INPUT`, not `/dev/video0`. To grab a test frame:

```bash
ffmpeg -hide_banner -f v4l2 -input_format mjpeg -video_size 1280x720 \
    -i /dev/v4l/by-id/<camera>-video-index0 -frames:v 1 -update 1 ~/test.jpg
```

Don't point an IR camera through glass or clear plastic.

## 4. System configuration

```bash
cd /opt/bunny-tracker
sudo cp deploy/pi/bunnycam.tmpfiles /etc/tmpfiles.d/bunnycam.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/bunnycam.conf
sudo mkdir -p /etc/systemd/journald.conf.d
sudo cp deploy/pi/journald-bunnycam.conf /etc/systemd/journald.conf.d/bunnycam.conf
sudo systemctl restart systemd-journald
sudo cp deploy/pi/bunnycam-*.service /etc/systemd/system/
sudo systemctl daemon-reload
```

Segments go to tmpfs at `/run/bunnycam/segments`, about 80 MB for the 10
minutes the agent keeps. The journald drop-in caps the whole system journal at
200 MB and one month. Don't use `run.sh` on the Pi.

## 5. Data, web app, and .env

On the workstation, from the repo root:

```bash
tar -czf data.tgz --exclude data/.env --exclude data/agent/segments \
    --exclude data/tmp --exclude "data/sessions.json*" data
(cd client && npm ci && npm run build)
tar -czf client-dist.tgz client/dist
scp data.tgz client-dist.tgz <user>@<pi>:~/
```

On the Pi:

```bash
cd /opt/bunny-tracker
sudo tar --no-same-owner -xzf ~/data.tgz -C /opt/bunny-tracker
sudo tar --no-same-owner -xzf ~/client-dist.tgz -C /opt/bunny-tracker
sudo chown -R bunnycam:bunnycam data client/dist
rm ~/data.tgz ~/client-dist.tgz
sudo ls -l --time-style=full-iso data/recordings | head
```

The listing must show the original dates, since capture time can fall back to
a clip's mtime. Without `client/dist` every page is a 500.

Write `data/.env` from the template in the top-level README:

```bash
sudo install -o bunnycam -g bunnycam -m 600 /dev/null data/.env
sudoedit data/.env
```

Leave out `PY_PORT`, `AGENT_SERVER_URL`, `FFMPEG_PATH`, and
`AGENT_SEGMENT_DIR`, which `bunnycam.env` sets. python-dotenv skips lines it
can't parse, so check the file. This prints lengths, not values:

```bash
sudo -u bunnycam server/.venv/bin/python -c "from dotenv import dotenv_values as d; print({k: (len(v) if v else repr(v)) for k, v in d('data/.env').items()})"
```

## 6. Move a promoted model

Only after a model has been promoted on the workstation:

```bash
server/.venv/bin/python deploy/pi/model_bundle.py pack server/models model-bundle.tar.gz
scp model-bundle.tar.gz <user>@<pi>:~/
```

On the Pi:

```bash
cd /opt/bunny-tracker
sudo systemctl stop bunnycam-agent
sudo tar --no-same-owner -xzf ~/model-bundle.tar.gz -C server/models
sudo chown -R bunnycam:bunnycam server/models
sudo -u bunnycam server/.venv/bin/python deploy/pi/model_bundle.py verify server/models \
    && sudo systemctl start bunnycam-agent
rm ~/model-bundle.tar.gz
journalctl -u bunnycam-agent -n 20    # expect "Models ready"
```

If `verify` fails, copy the bundle again before starting the agent.

## 7. Start the server and agent

```bash
sudo systemctl enable --now bunnycam-server bunnycam-agent
journalctl -u bunnycam-agent -f
```

The agent restarts every 5 seconds until the server and camera are ready, so
one restart right after enabling is normal. Before the tunnel is up, use
`ssh -L 3001:127.0.0.1:3001 <user>@<pi>` and open http://localhost:3001.

## 8. Tunnel

To reuse an existing tunnel, copy its `<tunnel-id>.json` to the Pi. To create
one, as your login user on the Pi:

```bash
cloudflared tunnel login
cloudflared tunnel create bunnycam-pi
cloudflared tunnel route dns --overwrite-dns bunnycam-pi <your-domain>
```

Install the credentials and config:

```bash
sudo install -d -o root -g bunnycam -m 750 /etc/cloudflared
sudo install -o root -g bunnycam -m 640 ~/<path>/<tunnel-id>.json /etc/cloudflared/
sed -e 's/<TUNNEL-ID>/<tunnel-id>/g' -e 's/<your-domain>/<domain>/' deploy/pi/cloudflared-config.example.yml | sudo tee /etc/cloudflared/config.yml >/dev/null
sudo chown root:bunnycam /etc/cloudflared/config.yml && sudo chmod 640 /etc/cloudflared/config.yml
```

Point every ingress `service` at `http://127.0.0.1:3001`, not `localhost`.
Stop any other connector for the same tunnel, then:

```bash
sudo systemctl enable --now bunnycam-tunnel
systemctl --no-pager status bunnycam-tunnel    # expect "Registered tunnel connection"
```

A Cloudflare 530 means the tunnel has no connector.

## 9. Optional LAN access

Run `sudo systemctl edit bunnycam-server` and add:

```ini
[Service]
ExecStart=
ExecStart=/opt/bunny-tracker/server/.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 3001 --proxy-headers --forwarded-allow-ips=127.0.0.1,::1
```

Keep `--forwarded-allow-ips` at loopback so LAN clients can't spoof their
address to the login rate limiter.

## 10. Reboot test

```bash
sudo reboot
systemctl --no-pager is-active bunnycam-server bunnycam-agent bunnycam-tunnel
sudo ls /run/bunnycam/segments
vcgencmd measure_temp
df -h /opt/bunny-tracker
```

## 11. Updating the Pi

```bash
cd /opt/bunny-tracker
sudo -u bunnycam git pull
```

Then, depending on what changed:

- `server/uv.lock`: rerun the `uv sync` line from step 2.
- `deploy/pi/*.service`: copy the units again and run `sudo systemctl daemon-reload`.
- `server/`: `sudo systemctl restart bunnycam-server`.
- `agent/`: rerun the build and `ctest` lines from step 2, then
  `sudo systemctl restart bunnycam-agent`.
- `client/`: rebuild `client/dist` on the workstation and copy it over as in
  step 5. No restart needed.

## 12. Pulling data to the workstation

Before a training run, from the repo root on the workstation:

```bash
deploy/pi/pull-data.sh <user>@<pi>     # or set BUNNYCAM_PI=<user>@<pi>
```

It copies the Pi's `data/` one way, keeping mtimes. The Pi's labels replace
the workstation's, and nothing on the workstation is deleted. `data/.env`,
sessions, and segments stay on the Pi.
