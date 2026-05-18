# TensorFlow GPU Workflow (Podman + WSL)

## Prerequisites

- Podman installed and running on Windows
- NVIDIA drivers up to date on Windows
- NVIDIA Container Toolkit installed in `podman-machine-default` WSL distro
- TensorFlow GPU image pulled: `docker.io/tensorflow/tensorflow:2.18.0-gpu-jupyter`

---

## Step 1 — Get the WSL IP Address

Open PowerShell and run:

```powershell
wsl -d podman-machine-default -- ip addr show eth0
```

Note the `inet` address (e.g. `172.28.48.123`). You will need this to access Jupyter in your browser.

Navigate to your project folder:

```powershell
cd F:\Learning\AI\eitc
```

---

## Step 2 — Start the Container (Terminal 1)

Enter the Podman WSL machine:

```powershell
wsl -d podman-machine-default
```

Then start the TensorFlow Jupyter container:

```bash
podman run -it --rm \
  -p 0.0.0.0:8888:8888 \
  --device nvidia.com/gpu=all \
  --security-opt=label=disable \
  -v "/mnt/f/Learning/AI/eitc:/tf/notebooks" \
  docker.io/tensorflow/tensorflow:2.18.0-gpu-jupyter
```

Wait for output like:

```
http://127.0.0.1:8888/tree?token=<your-token>
```

Copy the token from this URL.

---

## Step 3 — Open Jupyter in Browser

Navigate to:

```
http://<WSL_IP>:8888
```

For example:

```
http://172.28.48.123:8888
```

When prompted, paste the token from Step 2 into the **Password or token** field and click **Log in**.

Your project files are available under the **notebooks** folder.

---

## Step 4 — Run a Script (Terminal 2)

Open a second PowerShell window and run your script directly inside the container:

```powershell
wsl -d podman-machine-default -- podman exec -it $(podman ps -q) python /tf/notebooks/test.py
```

Replace `test.py` with the name of your script as needed.

Alternatively, open a terminal inside Jupyter (**File → New → Terminal**) and run:

```bash
python /tf/notebooks/test.py
```

---

## Notes

- The `-v` flag mounts `F:\Learning\AI\eitc` into the container at `/tf/notebooks`. Any files saved there persist after the container stops.
- The container is started with `--rm` so it is automatically removed when stopped. Your notebooks and scripts on F: are unaffected.
- The `--device nvidia.com/gpu=all` flag passes your RTX 2080 through to the container via CDI.
- `scikit-learn` is not included in the TensorFlow image. Install it inside the container when needed:

```bash
pip install scikit-learn
```

Note this install is temporary and will be lost when the container stops. To make it permanent, build a custom image (see below).

---

## Optional — Custom Image with scikit-learn Pre-installed

Create a `Dockerfile` in `F:\Learning\AI\eitc`:

```dockerfile
FROM docker.io/tensorflow/tensorflow:2.18.0-gpu-jupyter
RUN pip install scikit-learn
```

Build it:

```powershell
wsl -d podman-machine-default
podman build -t tf-ml:latest /mnt/f/Learning/AI/eitc
```

Then replace `docker.io/tensorflow/tensorflow:2.18.0-gpu-jupyter` with `tf-ml:latest` in the run command.