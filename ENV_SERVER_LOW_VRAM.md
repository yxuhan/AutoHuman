# Low-VRAM Server Environment Setup

This guide follows the standard server setup, with Qwen image editing and appearance selection handled through Alibaba Cloud Bailian APIs.

## 1. Get the Source Code

```bash
git clone --recursive https://github.com/yxuhan/AutoHuman
cd AutoHuman
```

## 2. Create the Conda Environments

Create two Conda environments:

```bash
apt-get update
apt-get install ffmpeg

conda create -n autohuman-geo python=3.10 pip -y
conda activate autohuman-geo
pip install -r requirements/torch-geo.txt
pip install -r requirements/geo.txt

conda create -n autohuman-rdf python=3.12 pip -y
conda activate autohuman-rdf
pip install -r requirements/torch-rdf.txt
pip install -r requirements/realdenseface.txt
```

The versions for each environment are:

- `autohuman-geo`: Python 3.10, PyTorch 2.3.1 + cu121, torchvision 0.18.1 + cu121. Used for STFR, 2DGS, OpenDelight, WildCap, and material super-resolution.
- `autohuman-rdf`: Python 3.12, PyTorch 2.8.0 + cu128, torchvision 0.23.0 + cu128. Used for RealDenseFace.

## 3. Install Native Components

### 3.1 Install the 2DGS CUDA Operators

```bash
conda activate autohuman-geo
cd external/STFR/reconstruction/2d-gaussian-splatting/submodules/diff-surfel-rasterization
pip install --no-build-isolation --no-deps .

cd ../simple-knn
NVCC_PREPEND_FLAGS="--pre-include float.h" pip install --no-build-isolation --no-deps .
```

### 3.2 Install ibug Face Detection and Alignment

```bash
conda activate autohuman-geo
cd external/STFR/registration/face_detection
git lfs pull
pip install -e .

cd ../face_alignment
pip install -e .
```

### 3.3 Install PyTorch3D

```bash
conda activate autohuman-geo
conda install https://anaconda.org/pytorch3d/pytorch3d/0.7.8/download/linux-64/pytorch3d-0.7.8-py310_cu121_pyt231.tar.bz2
```

### 3.4 Install tiny-cuda-nn

```bash
conda activate autohuman-geo
conda install --freeze-installed setuptools=80.9.0
cd external
git clone --recursive https://github.com/NVlabs/tiny-cuda-nn.git
git -C tiny-cuda-nn checkout 3daa6e5b8b8e0fa17971a1a20acfbb3754494b38
cd tiny-cuda-nn/bindings/torch
pip install --no-build-isolation --no-deps .
```

### 3.5 Install nvdiffrast

`autohuman-geo` uses version 0.3.3:

```bash
conda activate autohuman-geo
cd external
git clone https://github.com/NVlabs/nvdiffrast.git nvdiffrast-geo
git -C nvdiffrast-geo checkout 729261dc64c4241ea36efda84fbf532cc8b425b8
cd nvdiffrast-geo
pip install --no-build-isolation --no-deps .
```

`autohuman-rdf` uses version 0.4.0:

```bash
conda activate autohuman-rdf
cd external
git clone https://github.com/NVlabs/nvdiffrast.git nvdiffrast-rdf
git -C nvdiffrast-rdf checkout 253ac4fcea7de5f396371124af597e6cc957bfae
cd nvdiffrast-rdf
pip install --no-build-isolation --no-deps .
```

### 3.6 Install the RealDenseFace FLAME Solver

```bash
conda activate autohuman-rdf
pip install --no-build-isolation --no-deps chumpy==0.70
cd external/RealDenseFace
pip install --no-build-isolation --no-deps ./cuda_extensions/flame_solver
```

### 3.7 Install COLMAP

Follow the [official instructions](https://colmap.github.io/install.html) to install the CUDA version of COLMAP 3.12.6.

### 3.8 Build the FPIE OpenMP Backend

```bash
conda activate autohuman-geo
F=external/Fast-Poisson-Image-Editing
B="$PWD/.local/build/fpie"
cd "$F"
git clone https://github.com/pybind/pybind11.git pybind11
git -C pybind11 checkout 5b859901d8e6f1e8a2fce927d29b0f04d8a157f1
cd "$OLDPWD"
cmake -S "$F" -B "$B" -DCMAKE_BUILD_TYPE=Release -DPYBIND11_FINDPYTHON=ON \
  -DPython_EXECUTABLE="$(command -v python)" \
  -DPython_INCLUDE_DIR="$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
  -DCMAKE_DISABLE_FIND_PACKAGE_CUDA=TRUE -DCMAKE_DISABLE_FIND_PACKAGE_MPI=TRUE
cmake --build "$B" --target core_openmp --parallel 4
S=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
cp -r "$F/fpie" "$S/"
cp "$B"/fpie/core/openmp/core_openmp*.so "$S/fpie/"
python -c 'from fpie.process import ALL_BACKEND; assert "openmp" in ALL_BACKEND'
```

### 3.9 Check the Environment

```bash
conda activate autohuman-geo
python tools/doctor.py --low-vram
```

This checks the API profile's native dependencies without requiring local Qwen environments or weights. It does not call the cloud APIs or validate API credentials.

## 4. Download Models

### 4.1 DAViD Foreground Segmentation Model

```bash
mkdir -p models/DAViD
wget -O models/DAViD/foreground-segmentation-model-vitl16_384.onnx \
  https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models/foreground-segmentation-model-vitl16_384.onnx
```

### 4.2 OpenDelight Models

Download the [OpenDelight archive](https://drive.google.com/file/d/1bCIKOGNlKcGgObg5AeErUHkRTMuv0HHZ/view) and extract these two files:

```text
models/OpenDelight/base_delight_network.pth
models/OpenDelight/unet_enhancer.pth
```

### 4.3 RealDenseFace Models

Download the files from [this link](https://drive.google.com/file/d/1eLlN_BCFMn0jSo0lNwBFqtI6igTh7Nc3/view) and place them at the following paths:

```text
models/realdenseface/realdenseface/vitb.pth
models/realdenseface/facebox/face_box.pth
models/realdenseface/flame/flame_assets.npz
```

Register an account on the [FLAME website](https://flame.is.tue.mpg.de/) and obtain the following models:

```text
models/realdenseface/flame/flame2023.pkl
models/realdenseface/FLAME_masks.pkl
models/FLAME/2020/generic_model.pkl
```

### 4.4 AutoHuman Models

```bash
hf download yxuhan76/AutoHuman \
  models/metahuman_diffusion/best_ema.pth \
  --local-dir .
hf download yxuhan76/AutoHuman \
  models/metahuman_rcan/model_best.pt \
  --local-dir .
hf download yxuhan76/AutoHuman \
  models/eye_crease/best.pt \
  --local-dir .
```

### 4.5 Link the Downloaded Models to the Correct Locations

```bash
python tools/link_models.py
```

Missing local Qwen model entries reported by `tools/link_models.py` are expected for this API profile. Run it without `--strict`.

## 5. Get a Qwen API Key and Base URL

Open the [Alibaba Cloud Bailian console](https://bailian.console.aliyun.com/), create an **API Key** and obtain the **Base Url**. Ensure the key allow access to `qwen-image-2.1-turbo` (bald editing) and `qwen3.8-27b` (skin and iris selection).
