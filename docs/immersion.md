# Quest observer sessions

These four PC services present prerecorded or virtual scenes in the Quest client. They do not connect to a robot. The operator interface is in Chinese. Run only one session at a time on a trusted private LAN. The headset uses an unencrypted WebSocket. The control page listens on the PC's loopback address.

## Local material

Use a compatible Quest build and a separately prepared bank for each protocol. Keep the entire bank and all output directories outside the public checkout. The server checks the bank before accepting a headset.

| Protocol | Files in the private bank directory | Practice + test trials | Headset / console ports |
| --- | --- | --- | --- |
| v3 · Four preview conditions | `metadata.json`, `stimuli.json`, `key.csv`, `condition_order.csv`, `observer_trials.csv`, `private_stimulus_manifest.csv` | 4 + 48 | 8786 / 8787 |
| v4 · Gaze and plan changes | `bank.json` and the matching `<data_sha256>.bin` frame archive | 3 + 18 | 8786 / 8787 |
| v5 · Spatial preview | `bank.json` and `bank.sha256` | 4 + 48 | 8796 / 8797 |
| v6 · Immediate judgment | Its own `bank.json` and `bank.sha256` with the expected v5 source fingerprint | 4 + 36 | 8798 / 8799 |

The public release includes readers, validators and scoring code. It contains no question banks, answer keys, study credentials, responses or generated reports. Use anonymous slot codes. Obtain the required study approval and consent before any participant session.

## Start one service

Use PowerShell in the repository root with the project virtual environment and `websockets>=14,<16`, NumPy and SciPy installed. Arrange the private banks under `banks\v3`, `banks\v4`, `banks\v5` and `banks\v6` inside a private working directory. Run the following setup in both terminals.

```powershell
$py = '.\.venv\Scripts\python.exe'
$work = Read-Host 'Absolute path to your private working directory'
```

In the first terminal, set the PC address and run **one** of the four service commands. Each example uses the first available slot for that protocol. For another participant, use a new slot in both commands.

```powershell
$pc = Read-Host 'PC IPv4 on the headset LAN'

& $py tools\immersion_study.py serve --bind $pc --slot P01 --bank "$work\banks\v3" --out "$work\runs\v3-rehearsal"
& $py tools\immersion_study.py gaze serve --bind $pc --slot P01 --bank "$work\banks\v4" --out "$work\runs\v4"
& $py tools\immersion_study.py spatial serve --bind $pc --slot S01 --bank "$work\banks\v5" --out "$work\runs\v5"
& $py tools\immersion_study.py immediate serve --bind $pc --slot I01 --bank "$work\banks\v6" --out "$work\runs\v6"
```

The v3 example runs a rehearsal. Formal v3 collection requires separately reviewed material, a calibrated client, a study ID and a matching approval manifest. The other three examples start operator-controlled pilots. For solo practice in v4–v6, add `--self-test` and choose a separate output directory. That mode releases all blocks automatically.

## Pair and finish

Keep the Quest app closed. Connect one USB-authorized headset with the compatible client already installed. The helpers use `adb` on PATH and package `com.holosync.quest` by default. If needed, set `$env:HOLOSYNC_ADB` to the executable path and `$env:HOLOSYNC_QUEST_PACKAGE` to your app's Android package name. In the second terminal run only the matching command.

```powershell
& $py tools\quest_gaze_config.py --v3 --root "$work\runs\v3-rehearsal" --slot P01
& $py tools\quest_gaze_config.py --root "$work\runs\v4" --slot P01
& $py tools\quest_spatial_config.py --root "$work\runs\v5" --slot S01
& $py tools\quest_immediate_config.py --root "$work\runs\v6" --slot I01
```

1. The helper copies the slot's pairing file to `Application.persistentDataPath/immersion.json`. Launch the Quest app manually. Open the complete private console URL printed in the first terminal, including its access token.
2. Check the protocol and slot. Release practice and each block from the PC. In v3, complete the operator rating form after each block.
3. Wait for the headset and console to confirm completion. Exit the app, press Ctrl+C in the service terminal, then repeat the same pairing command with `--remove` to remove only the matching override.
4. If a response is pending, keep its files and restart with the same bank, slot, output folder, app build, PC address and port. Wait for acknowledgement before changing slots.

The output includes private session records, pairing credentials and exports. The v3 output also contains a copy of the bank. Restrict access to the entire working directory and the operator console URL.
