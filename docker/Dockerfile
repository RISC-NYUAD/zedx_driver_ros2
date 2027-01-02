# Base image, one per machine type. The Ubuntu version of the image decides the
# ROS distro: 24.04 -> jazzy, 22.04 -> humble.
#   Workstation (RTX GPU):        stereolabs/zed:5.3-gl-devel-cuda12.8-ubuntu24.04   jazzy
#   JetPack 6 Jetson / ZED Box:   stereolabs/zed:5.3.0-py-devel-l4t-r36.4            humble

FROM stereolabs/zed:5.3-gl-devel-cuda12.8-ubuntu24.04

ARG ROS_DISTRO=jazzy


ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV PIP_ROOT_USER_ACTION=ignore
ENV ROS_DISTRO=${ROS_DISTRO}

RUN apt update && apt upgrade -y

# Basic tools + ROS 2 apt repository
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    gnupg2 \
    lsb-release \
    ca-certificates \
    software-properties-common \
    && add-apt-repository universe \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo ${UBUNTU_CODENAME}) main" \
        > /etc/apt/sources.list.d/ros2.list \
    && apt-get update

# ROS 2 + dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-${ROS_DISTRO}-desktop \
    ros-${ROS_DISTRO}-rmw-zenoh-cpp \
    ros-${ROS_DISTRO}-rosidl-generator-dds-idl \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-vcstool \
    python3-opencv \
    python3-pip \
    python3-pytest \
    libyaml-cpp-dev \
    libeigen3-dev \
    libopencv-dev \
    nlohmann-json3-dev \
    libboost-all-dev \
    libspdlog-dev \
    libfmt-dev \
    sudo \
    tmux

COPY dependencies/ /workspace/ros2_ws/src/dependencies

# Learned RGB retargeting stack (workstation x86_64 only; ZED Box only streams cameras).
# PyTorch CUDA 12.8 for RTX 50-series (sm_120), YanjieZe/GMR, and NLF TorchScript weights.
# Keep numpy<2 for Ubuntu 24.04 / ROS 2 Jazzy binary compatibility.
RUN if [ "$(uname -m)" = "x86_64" ]; then \
        pip install --no-cache-dir --default-timeout=120 \
            --index-url https://download.pytorch.org/whl/cu128 \
            torch torchvision "numpy<2"; \
    fi

RUN if [ "$(uname -m)" = "x86_64" ]; then \
        pip install --no-cache-dir --default-timeout=120 --ignore-installed scipy \
            "numpy<2" \
            "scipy>=1.14,<1.16" \
            mujoco \
            mink \
            "qpsolvers[daqp]" \
            loop-rate-limiters \
            imageio \
            rich && \
        git clone --depth 1 https://github.com/YanjieZe/GMR.git /opt/GMR && \
        pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/GMR; \
    fi

RUN if [ "$(uname -m)" = "x86_64" ]; then \
        mkdir -p /opt/nlf/models && \
        curl -fL --retry 3 -o /opt/nlf/models/nlf_l_multi_0.3.2.patch6.torchscript \
            https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.patch6.torchscript; \
    fi

WORKDIR /workspace/ros2_ws

SHELL ["/bin/bash", "-c"]

RUN rosdep init
RUN rosdep update
RUN rosdep install --from-paths src --ignore-src -r -y --skip-keys scout_description

RUN source /opt/ros/${ROS_DISTRO}/setup.bash && \
    colcon build --symlink-install --parallel-workers $(( $(nproc) / 2 )) \
    --cmake-args \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    -DCMAKE_CXX_FLAGS="-Wl,--allow-shlib-undefined" \
    --no-warn-unused-cli

COPY docker/entrypoint.sh /entrypoint.sh

RUN chmod +x /entrypoint.sh

CMD ["/entrypoint.sh"]
