# Raspberry Pi deployment

Installs the server, capture agent, and Cloudflare tunnel on a Raspberry Pi 5
running 64-bit Raspberry Pi OS Lite. A separate workstation builds the web app,
keeps the clip archive, and trains. The units assume a `burrowd` system user
and a checkout at `/opt/burrowd`.

| File | Installed as |
|---|---|
| `burrowd-*.service`, `burrowd-*.timer` | `/etc/systemd/system/` |
| `burrowd.env` | read in place by the server and agent units |
| `burrowd.tmpfiles` | `/etc/tmpfiles.d/burrowd.conf` |
| `journald-burrowd.conf` | `/etc/systemd/journald.conf.d/burrowd.conf` |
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
sudo useradd --system --create-home --home-dir /var/lib/burrowd \
    --user-group --shell /usr/sbin/nologin --groups video burrowd
sudo git clone https://github.com/JoeyPatricio/Bunny-Tracker.git /opt/burrowd
sudo chown -R burrowd:burrowd /opt/burrowd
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
sudo -u burrowd -H sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
cd /opt/burrowd/server
sudo -u burrowd -H /var/lib/burrowd/.local/bin/uv sync --frozen --python 3.14
sudo -u burrowd .venv/bin/python -c "import onnxruntime; print(onnxruntime.get_available_providers())"
```

The last line must list `CPUExecutionProvider`. Don't delete
`/var/lib/burrowd/.local/share/uv/python/`, since the venv links to it.

```bash
sudo apt install -y cmake g++ libssl-dev nlohmann-json3-dev catch2 unzip
cd /opt/burrowd/agent
sudo -u burrowd -H scripts/fetch-onnxruntime.sh
sudo -u burrowd -H cmake --preset default
sudo -u burrowd -H cmake --build --preset default -j4
sudo -u burrowd -H ctest --preset default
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
cd /opt/burrowd
sudo cp deploy/pi/burrowd.tmpfiles /etc/tmpfiles.d/burrowd.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/burrowd.conf
sudo mkdir -p /etc/systemd/journald.conf.d
sudo cp deploy/pi/journald-burrowd.conf /etc/systemd/journald.conf.d/burrowd.conf
sudo systemctl restart systemd-journald
sudo cp deploy/pi/burrowd-*.service deploy/pi/burrowd-*.timer /etc/systemd/system/
sudo systemctl daemon-reload
```

Segments go to tmpfs at `/run/burrowd/segments`, about 80 MB for the 10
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
cd /opt/burrowd
sudo tar --no-same-owner -xzf ~/data.tgz -C /opt/burrowd
sudo tar --no-same-owner -xzf ~/client-dist.tgz -C /opt/burrowd
sudo chown -R burrowd:burrowd data client/dist
rm ~/data.tgz ~/client-dist.tgz
sudo ls -l --time-style=full-iso data/recordings | head
```

The listing must show the original dates, since capture time can fall back to
a clip's mtime. Without `client/dist` every page is a 500.

Write `data/.env` from the template in the top-level README:

```bash
sudo install -o burrowd -g burrowd -m 600 /dev/null data/.env
sudoedit data/.env
```

Leave out `PY_PORT`, `AGENT_SERVER_URL`, `FFMPEG_PATH`, and
`AGENT_SEGMENT_DIR`, which `burrowd.env` sets. python-dotenv skips lines it
can't parse, so check the file. This prints lengths, not values:

```bash
sudo -u burrowd server/.venv/bin/python -c "from dotenv import dotenv_values as d; print({k: (len(v) if v else repr(v)) for k, v in d('data/.env').items()})"
```

## 6. Move a promoted model

Only after a model has been promoted on the workstation:

```bash
server/.venv/bin/python deploy/pi/model_bundle.py pack server/models model-bundle.tar.gz
scp model-bundle.tar.gz <user>@<pi>:~/
```

On the Pi:

```bash
cd /opt/burrowd
sudo systemctl stop burrowd-agent
sudo tar --no-same-owner -xzf ~/model-bundle.tar.gz -C server/models
sudo chown -R burrowd:burrowd server/models
sudo -u burrowd server/.venv/bin/python deploy/pi/model_bundle.py verify server/models \
    && sudo systemctl start burrowd-agent
rm ~/model-bundle.tar.gz
journalctl -u burrowd-agent -n 20    # expect "Models ready"
```

If `verify` fails, copy the bundle again before starting the agent.

If the Pi already has the bundle's `rabbit.onnx`, add `--exclude=rabbit.onnx` to
the `tar` line. The heatmap cache and visit reviews are keyed on that file's
modification time, so replacing it discards them.

## 7. Start the server and agent

```bash
sudo systemctl enable --now burrowd-server burrowd-agent
journalctl -u burrowd-agent -f
```

The agent restarts every 5 seconds until the server and camera are ready, so
one restart right after enabling is normal. Before the tunnel is up, use
`ssh -L 3001:127.0.0.1:3001 <user>@<pi>` and open http://localhost:3001.

For [daily heatmaps](../../docs/pipeline.md#daily-heatmaps), install
`server/models/rabbit.onnx` and run `sudo systemctl enable --now burrowd-heatmaps.timer`.
The low-priority worker runs separately from capture with one CPU core
of quota and 512 MiB of memory. It checks again 30 seconds after finishing.
Check failures with `journalctl -u burrowd-heatmaps.service`.

For the [daily summary email](../../docs/pipeline.md#daily-summary-email), set
`EMAIL_USER`, `EMAIL_PASS` and `NOTIFY_TO` in `data/.env`. Send one with
`sudo systemctl start burrowd-summary.service`, then run
`sudo systemctl enable --now burrowd-summary.timer`.

## 8. Tunnel

To reuse an existing tunnel, copy its `<tunnel-id>.json` to the Pi. To create
one, as your login user on the Pi:

```bash
cloudflared tunnel login
cloudflared tunnel create burrowd-pi
cloudflared tunnel route dns --overwrite-dns burrowd-pi <your-domain>
```

Install the credentials and config:

```bash
sudo install -d -o root -g burrowd -m 750 /etc/cloudflared
sudo install -o root -g burrowd -m 640 ~/<path>/<tunnel-id>.json /etc/cloudflared/
sed -e 's/<TUNNEL-ID>/<tunnel-id>/g' -e 's/<your-domain>/<domain>/' deploy/pi/cloudflared-config.example.yml | sudo tee /etc/cloudflared/config.yml >/dev/null
sudo chown root:burrowd /etc/cloudflared/config.yml && sudo chmod 640 /etc/cloudflared/config.yml
```

Point every ingress `service` at `http://127.0.0.1:3001`, not `localhost`.
Stop any other connector for the same tunnel, then:

```bash
sudo systemctl enable --now burrowd-tunnel
systemctl --no-pager status burrowd-tunnel    # expect "Registered tunnel connection"
```

A Cloudflare 530 means the tunnel has no connector.

## 9. Optional LAN access

Run `sudo systemctl edit burrowd-server` and add:

```ini
[Service]
ExecStart=
ExecStart=/opt/burrowd/server/.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 3001 --proxy-headers --forwarded-allow-ips=127.0.0.1,::1
```

Keep `--forwarded-allow-ips` at loopback so LAN clients can't spoof their
address to the login rate limiter.

## 10. Reboot test

```bash
sudo reboot
systemctl --no-pager is-active burrowd-server burrowd-agent burrowd-tunnel
sudo ls /run/burrowd/segments
vcgencmd measure_temp
df -h /opt/burrowd
```

## 11. Updating the Pi

```bash
cd /opt/burrowd
sudo -u burrowd git pull
```

Then, depending on what changed:

- `server/uv.lock`: rerun the `uv sync` line from step 2.
- `deploy/pi/*.service` and `deploy/pi/*.timer`: copy the units again and run `sudo systemctl daemon-reload`.
- `server/`: `sudo systemctl restart burrowd-server`.
- `agent/`: rerun the build and `ctest` lines from step 2, then
  `sudo systemctl restart burrowd-agent`.
- `client/`: rebuild `client/dist` on the workstation and copy it over as in
  step 5. No restart needed.

## 12. Pulling data to the workstation

Before a training run, from the repo root on the workstation:

```bash
deploy/pi/pull-data.sh <user>@<pi> <cutoff>
```

`<cutoff>` is the date in the Pi's `HOLDOUT_CUTOFF`. Clips from that UTC day on
and their labels stay on the Pi. If its checkout is not `/opt/burrowd`, set
`BURROWD_PI_ROOT`.

It copies the Pi's `data/` one way, keeping mtimes. The Pi's labels replace
the workstation's, and nothing on the workstation is deleted. `data/.env`,
sessions, segments and the heatmap cache stay on the Pi.
