# DRIVE / Jetson Orin 与 Thor 工具链版本对照

> 整理时间：2026-12。DRIVE 平台（车规）和 Jetson 平台是两套软件栈，先分清：
> - **DRIVE AGX Orin / Thor**：DRIVE 平台，软件是 **DRIVE OS**（DriveOS）。
> - **Jetson Orin / Jetson Thor**：Jetson 平台，软件是 **JetPack**（含 L4T + CUDA + TensorRT）。
> Orin 使用 sm_87；Thor 的编译架构需按系统版本区分，不能一概写成 sm_110。

## 1. 总览表

| 平台 | 软件栈 | 版本 | 发布时间 | Ubuntu | CUDA Toolkit | nvcc | GPU 架构 | PyTorch 支持 | ARM64 libtorch |
|---|---|---|---|---|---|---|---|---|---|
| DRIVE Orin | DriveOS | 6.0.10.0（Orin 最新 6.x 生产版） | 2024-08 | 20.04 | 11.4.30（开发环境要求） | 随 Toolkit | sm_87 | 官方不支持，推荐 ONNX→TensorRT | 非官方；复用 JP5.1.x wheel 需验证 |
| Jetson Orin | JetPack | 5.1.4 | 2024-09 | 20.04 | 11.4.19 | 随 Toolkit | sm_87 | 最高官方 wheel 为 2.1.0a0（23.06；另含 2.0 等） | wheel 内含 libtorch，C++ 使用需验证 |
| Jetson Orin | JetPack | 6.0 | 2024-05 | 22.04 | 12.2.12 | 随 Toolkit | sm_87 | 2.4–2.5（生产版；2.3 属于 6.0 DP） | wheel/NGC 内含 libtorch，C++ 使用需验证 |
| Jetson Orin | JetPack | 6.1 | 2024-11 | 22.04 | 12.6.10 | 随 Toolkit | sm_87 | 2.5–2.6（2.5 为 wheel 24.09；2.6 为 NGC） | wheel/NGC 内含 libtorch，C++ 使用需验证 |
| Jetson Orin | JetPack | 6.2 | 2025-01 | 22.04 | 12.6.10 | 随 Toolkit | sm_87 | 2.7–2.8（NGC 25.02–25.06） | NGC 内含 libtorch，C++ 使用需验证 |
| Jetson Orin | JetPack | 7.2 | 2026-06 | 24.04 | 13.2.1 | 随 Toolkit | sm_87 | PyTorch 官方 cu132 AArch64 wheel，见注 | wheel 内含 libtorch，C++ 使用需验证 |
| DRIVE Thor | DriveOS | 7.0.3 | 2025-05 | 24.04 | 12.8（包版本 12.8.10） | 随 Toolkit | sm_101（CC 10.1，见注） | 官方不支持，推荐 ONNX→TensorRT | 非官方；无官方包，源码编译需验证 |
| DRIVE Thor | DriveOS | 7.2.5（Early Access） | 2026-08 | 24.04 | 13.3 | 随 Toolkit | sm_110 | 官方不支持，推荐 ONNX→TensorRT | 非官方；复用 JP7.x wheel 需验证 |
| Jetson Thor | JetPack | 7.0 | 2025-08 | 24.04 | 13.0.0 | 随 Toolkit | sm_110 | 2.8–2.10a0（NGC 25.08–25.11） | NGC 内含 libtorch，C++ 使用需验证 |
| Jetson Thor | JetPack | 7.1 | 2026-01 | 24.04 | 13.0.0 | 随 Toolkit | sm_110 | 2.10a0–2.15a0（NGC 25.12–26.11） | NGC 内含 libtorch，C++ 使用需验证 |
| Jetson Thor | JetPack | 7.2 | 2026-06 | 24.04 | 13.2.1 | 随 Toolkit | sm_110 | PyTorch 官方 cu132 AArch64 wheel，见注 | wheel 内含 libtorch，C++ 使用需验证 |

### CUDA Toolkit 版本差异

| 平台与软件栈 | CUDA | 主要区别 |
|---|---|---|
| DRIVE Orin / DriveOS 6.0.10 | 11.4.30 | DriveOS 6 的 Orin 工具链，API/编译器较旧 |
| Jetson Orin / JP5.1.4 | 11.4.19 | 同为 11.4，但属于 Jetson 包；与 DriveOS 的小版本/补丁不同 |
| Jetson Orin / JP6.0 | 12.2.12 | 升级到 CUDA 12；JetPack 6 首个生产工具链，支持 Ubuntu 22.04 |
| Jetson Orin / JP6.1、6.2 | 12.6.10 | 编译器/库更新；两个 JP 版本的 Toolkit 相同，差异主要在 L4T 和其他 SDK |
| Jetson Orin / JP7.2 | 13.2.1 | 编译器/库更新，Orin 仍使用 sm_87 |
| DRIVE Thor / DriveOS 7.0.3 | 12.8 | 增加 Blackwell/sm_101 支持；使用 DriveOS target 库 |
| DRIVE Thor / DriveOS 7.2.5 | 13.3 | 面向 DriveOS Thor/sm_110，编译器与库更新 |
| Jetson Thor / JP7.0、7.1 | 13.0.0 | 支持 Thor sm_110/Arm SBSA，移除旧架构支持；两个 JP 版本的 Toolkit 相同 |
| Jetson Thor / JP7.2 | 13.2.1 | 与 Orin 共用 JP7.2 工具链，Thor 使用 sm_110 |

注：
- JetPack 7.0/7.1 和 DriveOS 7.2.5 仅支持 Thor；Orin 从 JetPack 7.2 加入，DriveOS 停留在 6.0.x。
- DRIVE Thor 7.0.3 使用 sm_101；Jetson Thor 和 DriveOS 7.2 使用 sm_110。实际以 deviceQuery 和 `nvcc --list-gpu-arch` 为准。
- JP7.2 的 PyTorch 使用官方 cu132 AArch64 wheel；NVIDIA Jetson 兼容表尚未列出 JP7.2。

## 2. CMake

JetPack 和 DriveOS 都不随 SDK 打包 CMake，一般用系统 apt 安装（或 Kitware 官方源装新版）：

| 系统 | 系统 apt 自带 CMake |
|---|---|
| Ubuntu 20.04（DriveOS 6.0 / JP 5） | 3.16.3 |
| Ubuntu 22.04（JP 6.x） | 3.22.1 |
| Ubuntu 24.04（DriveOS 7.x / JP 7.x） | 3.28.3 |

注意事项：
- CMake ≥ 3.8 才支持 `LANGUAGES CUDA`；`CMAKE_CUDA_ARCHITECTURES` 需要 **CMake ≥ 3.18**。在 Ubuntu 20.04 的 CMake 3.16 上该变量会被忽略，需改用 `-gencode arch=compute_87,code=sm_87` 或升级 CMake。
- `CMAKE_CUDA_COMPILER` 一般显式指定 `/usr/local/cuda/bin/nvcc`。
- DRIVE 平台通常是在 x86 主机上交叉编译（`-DCMAKE_TOOLCHAIN_FILE=...toolchain-aarch64-linux.cmake`、`-DTARGET_FS=/drive/temp`），DriveOS 7 主机要求 Ubuntu 24.04 + 较新 NVIDIA 驱动。

## 3. PyTorch 支持说明

- **DRIVE 平台**：NVIDIA 官方不承诺 PyTorch 支持，官方建议是 ONNX 导出后走 TensorRT（TensorRT 10.10.10 for DriveOS 7.0.3 标注测试过 PyTorch ≥ 2.0，仅指模型导出侧）。
- **非官方尝试，均需实机验证**：
  - DriveOS 6.0.10（Orin，CUDA 11.4，aarch64）：可尝试 JetPack 5.1.x 的 ARM64 wheel（如 `torch-2.1.0a0+41361538`）或源码编译。
  - DriveOS 7.0.3（Thor，CUDA 12.8）：没有官方 PyTorch/libtorch 包；源码编译还需确认 PyTorch 对 sm_101 的支持。
  - DriveOS 7.2.5（Thor，CUDA 13.3）：可尝试 CUDA 13.x 的 ARM64 构建，但复用 Jetson/PyTorch wheel 不代表与 DriveOS 正式兼容。
  - CUDA 主版本、GPU 架构、依赖库和 C++ ABI 不匹配时，会在链接、加载或 GPU 算子执行阶段失败。
- **Jetson 平台**：NVIDIA 的 `PyTorch for Jetson Platform` 兼容表给出官方 wheel/NGC 对应关系：
  - JP 5.1.x：torch 2.1.0a0（wheel 23.06）、torch 2.0.0（23.05）等
  - JP 6.0 生产版：torch 2.4.0a0（wheel 24.05 / 24.07）、torch 2.5.0a0（NGC 24.08）
  - JP 6.1：torch 2.5.0a0（wheel 24.09）、torch 2.6.0a0（NGC 24.11–25.01）
  - JP 6.2：torch 2.7–2.8（NGC 25.02–25.06）
  - JP 7.0（Thor）：torch 2.8.0a0–2.10.0a0（NGC 25.08–25.11）
  - JP 7.1（Thor）：torch 2.10.0a0–2.15.0a0（NGC 25.12–26.11）
  - JP 7.2（Orin/Thor）：可使用 PyTorch 官方 cu132 AArch64 wheel；具体版本按 Python 版本和 PyTorch 官方索引选择，不写死为 2.15.0

### ARM64 libtorch 支持情况

libtorch 是 PyTorch 的 C++ 库与头文件集合。wheel/NGC 内含 libtorch，不等于 NVIDIA 对独立 libtorch C++ 用法做了单独认证；能否运行取决于目标 SM 架构、CUDA、依赖库和 C++ ABI：

| 平台 / 软件栈 | ARM64 libtorch | 说明 |
|---|---|---|
| DRIVE Orin / DriveOS 6.0.10 | 非官方 | 可尝试提取 JP5.1.x ARM64 wheel 中的 libtorch，CUDA/SM87/ABI 均需验证 |
| DRIVE Thor / DriveOS 7.0.3 | 非官方 | CUDA 12.8、sm_101；无官方包，源码编译及运行均需验证 |
| DRIVE Thor / DriveOS 7.2.5 | 非官方 | 可尝试 CUDA 13.x ARM64 构建中的 libtorch，复用 Jetson wheel 需实测 |
| Jetson Orin / JetPack 5.1.4 ~ 7.2 | 非独立认证 | PyTorch wheel/NGC 内含 libtorch；按官方 PyTorch 兼容关系选择，C++ 项目自行验证 |
| Jetson Thor / JetPack 7.0 ~ 7.2 | 非独立认证 | NGC/PyTorch ARM64 wheel 内含 libtorch；确认构建包含 sm_110 |
| 通用 ARM64 构建 | 按实际构建判断 | 不能一概认定可用或不可用；必须检查是否包含 sm_87/sm_101/sm_110，并匹配 CUDA 和 ABI |

结论：Jetson 的官方 PyTorch wheel/NGC 通常内含 libtorch，但官方兼容表针对 PyTorch，不是独立 libtorch 认证；DRIVE 上所有复用或源码编译方案均属非官方，正式部署仍优先 ONNX → TensorRT。

## 4. 实用速查

- 查看本机版本：
  ```bash
  cat /etc/nv_tegra_release      # JetPack / L4T 版本（Jetson）
  nvcc --version                 # CUDA / nvcc
  cmake --version                # CMake
  python -c "import torch; print(torch.__version__, torch.version.cuda)"
  nvcc --list-gpu-arch           # 当前 nvcc 支持的 arch
  ```
- 编译目标：
  - Orin：`-arch=sm_87` / CMake `CMAKE_CUDA_ARCHITECTURES 87`
  - DRIVE Thor + DriveOS 7.0.3：设备上报 CC 10.1 时使用 `-arch=sm_101` / CMake `CMAKE_CUDA_ARCHITECTURES 101`
  - Jetson Thor、DRIVE Thor + DriveOS 7.2：`-arch=sm_110` / CMake `CMAKE_CUDA_ARCHITECTURES 110`
  - 最终以设备的 deviceQuery 和当前 nvcc 支持的 arch 列表为准

## 参考来源

- DRIVE OS 6.0.10 requirements（CUDA 11.4.30）：https://developer.nvidia.com/docs/drive/drive-os/6.0.10/public/drive-os-linux-installation/common/topics/installation/get-started/intro.html
- DRIVE OS 7.2.5 下载页（CUDA 13.3 / TensorRT 11.0.1 / Ubuntu 24.04）：https://developer.nvidia.com/drive/downloads
- DriveOS 7.x Migration Guide（CUDA 11.4→12.8、SoC 支持表）：https://developer.nvidia.com/docs/drive/drive-os/7.0.3/public/NVIDIA_DriveOS_7.0.3_Migration_Guide.pdf
- TensorRT 10.10.10 for DriveOS 7.0.3（CUDA 12.8、PyTorch ≥ 2.0）：https://developer.nvidia.com/docs/drive/drive-os/7.0.3/public/drive-os-tensorrt-release-notes/release-properties.html
- PyTorch for Jetson Platform Release Notes（各 JetPack 对应 PyTorch 版本）：https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html
- JetPack 5.1.4 Release Notes（CUDA 11.4.19）：https://docs.nvidia.com/jetson/jetpack/5.1.4/release-notes/index.html
- JetPack 6.0 Release Notes（CUDA 12.2.12）：https://docs.nvidia.com/jetson/jetpack/6.0/release-notes/index.html
- JetPack 6.1 Release Notes（CUDA 12.6.10）：https://docs.nvidia.com/jetson/jetpack/6.1/release-notes/index.html
- JetPack 6.2 Release Notes（CUDA 12.6.10）：https://docs.nvidia.com/jetson/jetpack/6.2/release-notes/index.html
- JetPack 7.0 Archive（仅 Thor，CUDA 13.0.0）：https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.0
- JetPack 7.1 Archive（仅 Thor，CUDA 13.0.0）：https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.1
- JetPack 7.2 Archive（新增 Orin，CUDA 13.2.1 / Ubuntu 24.04）：https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.2
- PyTorch 官方 cu132 wheel 索引（含 AArch64）：https://download.pytorch.org/whl/cu132/torch/
- CUDA 12.8 Features（SM101 编译支持）：https://docs.nvidia.com/cuda/archive/12.8.0/cuda-features-archive/index.html
- DRIVE Thor 7.0.3 deviceQuery 记录（CC 10.1）：https://forums.developer.nvidia.com/t/nvidia-drive-detailed-specs/352616
- CUDA 13.0 Release Notes（SM110 支持）：https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/
- NVIDIA 论坛：PyTorch not officially supported on DRIVE platform：https://forums.developer.nvidia.com/t/py-torch-error-torch-not-compiled-with-cuda-enabled/362184/2
