FROM ubuntu:24.04 AS arrayfire-build

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    ninja-build \
    git \
    ca-certificates \
    libboost-dev \
    libopenblas-dev \
    liblapacke-dev \
    libfftw3-dev \
    libfreeimage-dev \
    libspdlog-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp

RUN git clone \
    --branch v3.10.0 \
    --depth 1 \
    --recursive \
    https://github.com/arrayfire/arrayfire.git

RUN cmake -S arrayfire -B arrayfire/build -G Ninja \
    -DCMAKE_CXX_FLAGS="-w" \
    -DCMAKE_C_FLAGS="-w" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/opt/arrayfire \
    -DAF_BUILD_CPU=ON \
    -DAF_BUILD_CUDA=OFF \
    -DAF_BUILD_OPENCL=OFF \
    -DAF_BUILD_ONEAPI=OFF \
    -DAF_BUILD_UNIFIED=OFF \
    -DAF_BUILD_FORGE=OFF \
    -DAF_BUILD_EXAMPLES=OFF \
    -DAF_BUILD_DOCS=OFF \
    -DAF_COMPUTE_LIBRARY=FFTW/LAPACK/BLAS \
    -DBUILD_TESTING=OFF

RUN cmake --build arrayfire/build --parallel 2 \
    && cmake --install arrayfire/build

FROM ubuntu:24.04

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    ninja-build \
    ccache \
    git \
    wget \
    ca-certificates \
    gzip \
    tar \
    libopenblas-dev \
    liblapacke-dev \
    libfftw3-dev \
    libfreeimage-dev \
    libspdlog-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=arrayfire-build /opt/arrayfire /opt/arrayfire

RUN ldconfig && \
    ldd /opt/arrayfire/lib/libafcpu.so | tee /tmp/dependencies.txt && \
    ! grep -q "not found" /tmp/dependencies.txt

ENV CMAKE_PREFIX_PATH=/opt/arrayfire

WORKDIR /workspace