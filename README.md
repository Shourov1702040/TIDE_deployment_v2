# TIDE on real devices (version 2.1)

**If you already used version 1:** copy the new `cloud_server` and `edge_server` over the old folders on **all three devices** and let the system replace the files. Keep the folders `layer_cache` (mini PC) and `store` (Pis), so that nothing has to be downloaded or sent again. Old and new programs do not work together.

**If you already copied the version 2 of 25 December:** only `cloud_server` on the mini PC has changed. The window of the cloud server must show "version 2.1".

New in version 2: the speed of the Wi-Fi is recorded many times. AS-R and TIDE choose their safety margin and their reserve from these recordings, as described in the paper.

One computer is the **cloud server** (your Windows mini PC). Every Raspberry Pi is an **edge server**. The edge servers find the cloud server in the local network and connect to it through Python sockets. You type `start` on the cloud server, and all results are saved there in `cloud_server/results/`.

```
        Windows mini PC                    cloud_server/   run this first
         /          \                      TCP port 9000 (found through UDP port 9001)
  Raspberry Pi 1 --- Raspberry Pi 2        edge_server/    run this on each Pi
                                           the Pis load layers from each other on TCP port 9002
```

## 1. Prepare (once)

**All devices** must be in the same local network. Use your own router if you can. University and guest networks often block devices from reaching each other; then the experiment cannot run. For results that fit the paper, connect both Raspberry Pis by **Wi-Fi**, not by cable.

**Mini PC (cloud server)**
1. Install Python 3.9 or newer from python.org and tick "Add python.exe to PATH".
2. Copy the folder `cloud_server` to the mini PC, for example to the Desktop. Unzip it first.
3. Right-click `ALLOW_FIREWALL.bat` and choose **Run as administrator**.
4. Switch off sleep mode for the time of the experiment.

**Each Raspberry Pi (edge server)**, also the one with Kali Linux
1. Copy the folder `edge_server` to it (USB stick or `scp`). Nothing has to be installed; `python3` is already there.
2. Keep at least 3 GB of free space.

## 2. Run

1. **Mini PC:** double-click `START_CLOUD.bat`. The first start installs numpy and scipy. Wait for "cloud server, version 2.1, is ready".
2. **Each Pi:** open a terminal in the folder `edge_server` and type

       python3 edge_server.py

   Both consoles must report the connection. If a Pi keeps searching, use the IP address that the cloud server shows: `python3 edge_server.py --cloud 192.168.1.10`
3. **Mini PC:** type `quick` and press Enter. This tests the whole procedure in roughly twenty minutes. It must end with "FINISHED".
4. **Mini PC:** type `start` and press Enter. The full experiment takes about four to five hours on a Raspberry Pi 4 and 5 with SD cards. After the measurements at the beginning, it shows an estimate. You can leave it alone. Do not use the devices for other work meanwhile.

| Command | Effect |
|---|---|
| `start` | full experiment |
| `quick` | short test |
| `status` | connected edge servers |
| `clean` | delete the experiment's layers on the Pis, when you are finished |
| `exit` | stop the cloud server |

## 3. Send the results

After `start`, there is one new folder and one zip file with the same content in `cloud_server/results/`, for example `run_2026-12-28_10-15-00.zip`. **Send that zip file, and that of the quick test.** Do not change the files. They contain every single measurement, so all numbers can be recalculated. They also contain device names, local IP addresses and models of your devices, but no passwords and no personal files.

Please also note, because the programs cannot detect it:
- the exact models of the Pis and their storage (SD card, USB SSD, ...),
- the Wi-Fi standard or router model, the distance between the devices, and walls between them.

## 4. What is measured

| Part | What happens | File |
|---|---|---|
| Layers | The mini PC downloads real layers of official ARM64 Docker images and sends them to the Pis | `fleet.json` |
| Hashing | Each Pi hashes each layer three times, read from its storage device | `hashing.csv` |
| Links | Speed between the Pis in both directions, before and after | `links.csv` |
| Link states | 99 recordings of the Wi-Fi speed before the plans are made, spread over the first part of the run, and further ones during the rounds. They show whether the reserve is large enough | `states.csv` |
| Loading images | Copies are altered or deleted. A Pi loads an image from its own copies and from the other Pi. Predicted and measured time are compared: steady bandwidth, varying bandwidth, both Pis at the same time | `loads.csv` |
| Verification | Rounds of AS, AS-R and TIDE and some full scans, on intact files and with the worst damage for each policy. In part of the rounds, Pis really close their connection and reconnect | `rounds.csv` |

A round is reported as damage, unresolved or certified. The time of the cloud server's own hashing is recorded separately (`cloud_hash_s`), so the latency can be given with and without hashes that were prepared in advance.

Only files in `edge_server/store/` are altered. They belong to the experiment and are restored afterwards.

## 5. If something goes wrong

| Message or problem | What to do |
|---|---|
| "... is not connected. Waiting for it" | Start `edge_server.py` again on that Pi within 15 minutes; the run then goes on by itself |
| "still searching for the cloud server" | Run `ALLOW_FIREWALL.bat` as administrator, check that all devices are in the same network, or use `--cloud <IP address>` |
| "cannot load files from ..." | The Pis cannot reach each other. Use a router that does not isolate Wi-Fi devices, and check firewalls on the Pis (Kali: `sudo ufw status`) |
| "Docker Hub cannot be used" | The run continues with random files of the same sizes and records this. For real layers, connect the mini PC to the internet, type `start` again |
| "THE RUN STOPPED: ... does not answer" | The Pi was off or without network for more than 15 minutes. Start `edge_server.py` again and type `start`. Layers that are already there are not sent again |
| Lines with "HighsMipSolverData" | Harmless messages of the solver while the plans are made |
| Not enough free space | Lower `images_per_run` in `cloud_server/config.json` |
| You want to stop | Ctrl+C on the mini PC. Results so far are kept |

## 6. Settings

`cloud_server/config.json`: `rounds` and `loss_rounds` (verification rounds per policy without and with connection losses), `states_select` and `states_calibrate` (recordings of the links; at least 19 for each), `loads` (image loads per bandwidth condition), `images_per_run`, `max_image_mb`, `tau`, `delta`, `deadline_s` (`"auto"` sets it from the measured links, so that some images are close to the deadline). If the run would take too long, lower `rounds` to 60. Please do not change `tau`, `delta`, `alpha` or `seed`.

`secret` protects the messages and must be the same in both `config.json` files. The edge server only accepts requests from a cloud server that knows it. Change it if other people use the network, and stop the programs after the experiment.

More edge servers can be added at any time: copy the folder `edge_server` to another device and start it there before you type `start`.

## 7. The code

| File | Content |
|---|---|
| `cloud_server/cloud_server.py` | Console and commands |
| `cloud_server/edges.py` | Socket server: discovery, connections, requests |
| `cloud_server/experiment.py` | The experiment and the verification rounds |
| `cloud_server/layers.py` | Selection and download of the images |
| `cloud_server/report.py` | Summary, computed from the result files |
| `cloud_server/tide/` | TIDE, AS and AS-R, the same code as in the paper |
| `edge_server/edge_server.py` | Socket client: finds the cloud server, connects, reconnects, answers requests |
| `edge_server/peer.py` | Exchange of layers between edge servers |
| `edge_server/storage.py` | Files, hashes, damage, device information |
| `protocol.py` (in both folders) | Message format and authentication |
