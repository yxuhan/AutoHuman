# AutoHuman: Automatic MetaHuman Creation from a Smartphone Video

![AutoHuman teaser](docs/assets/teaser.jpg)

[Yuxuan Han](https://yxuhan.github.io/) and [Feng Xu](https://xufeng.site/)

Technical Report, 2026.12

[Project Page](https://yxuhan.github.io/AutoHuman/index.html) | [Paper](https://arxiv.org/abs/2612.21482) | [Tutorial (English)](https://www.youtube.com/watch?v=8mRET_xHBbo) | [Tutorial (中文)](https://www.bilibili.com/video/BV1HLUazAEi2)

AutoHuman is a fully automatic pipeline that creates a personalized, animatable MetaHuman from a single smartphone video captured in the wild.

## Usage

### System Architecture

AutoHuman runs across two machines connected via SSH:

- **Windows PC:** runs Unreal Engine 5.8 to solve the MetaHuman Identity, create the character, and import the reconstructed geometry and materials into your UE project.
- **Ubuntu GPU server:** processes the input video and performs geometry reconstruction, illumination removal, material reconstruction, and texture transfer and completion.

You start the pipeline on Windows using the Python interpreter bundled with UE 5.8. The client coordinates both machines and transfers the required data automatically; the personalized MetaHuman is saved in your Windows UE project.

> **Note:** If your Windows PC has a CUDA-capable NVIDIA GPU, we recommend installing Ubuntu under WSL 2 on the same machine to serve as the Ubuntu GPU server. UE 5.8 runs on Windows, while reconstruction runs in WSL 2; configure SSH access from the Windows client to WSL and follow the server setup guide below. See the [official WSL GPU setup guide](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gpu-compute).


### Windows Setup

Follow [ENV_LOCAL.md](ENV_LOCAL.md) to install UE 5.8 and configure the local Windows environment.

### Ubuntu Server Setup

Choose the server setup guide for your hardware:

| Server profile | GPU VRAM | System RAM | Setup guide |
| --- | --- | --- | --- |
| Standard | 24 GB or more (e.g. RTX 3090) | 32 GB or more | [ENV_SERVER.md](ENV_SERVER.md) |
| Low VRAM | 11 GB or more (e.g. RTX 2080ti) | 16 GB or more | [ENV_SERVER_LOW_VRAM.md](ENV_SERVER_LOW_VRAM.md) |

> **Note:** The main difference between the two profiles is how Qwen runs: the standard profile deploys the models locally, while the low-VRAM profile calls the Qwen APIs, at an estimated API cost of **US$0.30 per AutoHuman run**. The low-VRAM profile also enables memory-saving techniques, including gradient checkpointing during optimization.

### Tips for Better Performance

For better reconstruction quality, follow these capture guidelines:

- **Keep the subject still.** Maintain a fixed head position and a consistent neutral facial expression throughout the recording.
- **Move the camera slowly and smoothly** to avoid motion blur.
- **Capture a wide range of viewpoints** to cover as much of the facial surface as possible.
- **Keep the entire face in every frame**, including the forehead, chin, and both sides of the face.
- **Let the face fill as much of the image as possible** while keeping it fully within the frame.
- **Keep the eyes open throughout the recording.**
- **Maintain a fixed gaze.** Ask the subject to look at a fixed point in the scene rather than following the camera or looking at the photographer.

Example capture video: [Google Drive link](https://drive.google.com/file/d/1zwl7SW_aEsNBpEqpTHpCewi6RjE4NwOe/view?usp=sharing).

### Run AutoHuman

First, clone AutoHuman on your **Windows PC** and create the local configuration file:

```powershell
git clone https://github.com/yxuhan/AutoHuman.git
cd AutoHuman
Copy-Item configs/local.example.json configs/local.json
```

In `configs/local.json`, update the following fields to match your Windows PC and Ubuntu server:

| Setting | What to enter |
| --- | --- |
| `remote.ssh` | SSH command as an argument array, e.g. `["ssh", "-p", "22", "user@server"]`, or `["ssh", "gpu-server"]` if you have configured that SSH alias. |
| `remote.repo` | Absolute path to the AutoHuman repository on Ubuntu, e.g. `/srv/AutoHuman`. |
| `remote.conda_env` | Server Conda environment used to launch the pipeline, normally `autohuman-geo`. |
| `ue.engine` | UE 5.8 installation directory on Windows, e.g. `D:/UE_5.8`. |
| `ue.project` | Absolute path to the target Windows `.uproject` file, e.g. `D:/UnrealProjects/Characters/Characters.uproject`. |

> **Note:** Connect to the server once using the same SSH user, host, and port to verify the host and confirm that key-based login works without a password prompt. The client uses this connection to coordinate the Ubuntu server and your local UE project.

Then, run the following commands in PowerShell from the **Windows PC** AutoHuman repository root after configuring both environments. Adjust the UE Python path, video path, and server GPU index for your setup.

#### Standard

```powershell
& 'D:/UE_5.8/Engine/Binaries/ThirdParty/Python3/Win64/python.exe' `
    -u                                 <# Stream Python logs without buffering. #> `
    -B                                 <# Avoid writing Python bytecode files. #> `
    run.py                             <# Start the Windows AutoHuman client. #> `
    --config 'configs/local.json'      <# Load the Windows UE and server SSH configuration. #> `
    --name 'Subject01'                 <# Set a unique job name for outputs and resuming. #> `
    --video 'D:/Videos/subject.mov'    <# Select the input video on the Windows PC. #> `
    --bald                             <# Enable optional hair removal using local Qwen. #> `
    --qwen-cpu-offload                 <# Remove this flag if your GPU has 32 GB of VRAM or more. #> `
    --eye-crease                       <# Refine the Identity solve with detected eye creases. #> `
    --device 0                         <# Select the CUDA GPU index on the Ubuntu server. #>
```

#### Low VRAM

```powershell
& 'D:/UE_5.8/Engine/Binaries/ThirdParty/Python3/Win64/python.exe' `
    -u                                   <# Stream Python logs without buffering. #> `
    -B                                   <# Avoid writing Python bytecode files. #> `
    run.py                               <# Start the Windows AutoHuman client. #> `
    --config 'configs/local.json'        <# Load the Windows UE and server SSH configuration. #> `
    --name 'Subject01API'                <# Set a unique job name for outputs and resuming. #> `
    --video 'D:/Videos/subject.mov'      <# Select the input video on the Windows PC. #> `
    --bald                               <# Enable optional hair removal using the Qwen API. #> `
    --eye-crease                         <# Refine the Identity solve with detected eye creases. #> `
    --low-vram                           <# Use Qwen APIs and memory-saving optimization. #> `
    --qwen-api-key '<your Qwen API key>' <# Authenticate Qwen API calls with your Bailian key. #> `
    --qwen-base-url 'https://dashscope.aliyuncs.com' <# Paste the API Host for your key's region with or without https://. #> `
    --device 0                           <# Select the CUDA GPU index on the Ubuntu server. #>
```

## Contact

If you have any questions or are interested in collaboration, please contact Yuxuan Han (hanyx22@mails.tsinghua.edu.cn).

## Citation

Please include the following citation if it helps your research:

```bibtex
@techreport{han2026autohuman,
    author = {Han, Yuxuan and Xu, Feng},
    title = {AutoHuman: Automatic MetaHuman Creation from a Smartphone Video},
    institution = {Tsinghua University},
    type = {Technical Report},
    year = {2026}
}
```
