#!/usr/bin/env bash

set -euo pipefail

# MNIST
if [[ ! -f data/mnist/train-images.idx3-ubyte ||
      ! -f data/mnist/train-labels.idx1-ubyte ||
      ! -f data/mnist/t10k-images.idx3-ubyte ||
      ! -f data/mnist/t10k-labels.idx1-ubyte ]]; then
    mkdir -p data/mnist

    (
        cd data/mnist

        for file in train-images train-labels t10k-images t10k-labels; do
            if [[ "$file" == *images ]]; then
                suffix=idx3
            else
                suffix=idx1
            fi

            wget -nv -O "$file.$suffix-ubyte.gz" \
                "https://storage.googleapis.com/cvdf-datasets/mnist/$file-$suffix-ubyte.gz"

            gzip -df "$file.$suffix-ubyte.gz"
        done
    )
fi

# CIFAR-10
if [[ ! -f data/cifar10/data_batch_1.bin ||
      ! -f data/cifar10/data_batch_2.bin ||
      ! -f data/cifar10/data_batch_3.bin ||
      ! -f data/cifar10/data_batch_4.bin ||
      ! -f data/cifar10/data_batch_5.bin ||
      ! -f data/cifar10/test_batch.bin ]]; then
    mkdir -p data/cifar10

    wget -nv -O /tmp/cifar-10-binary.tar.gz \
        https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz

    tar -xzf /tmp/cifar-10-binary.tar.gz \
        -C data/cifar10 --strip-components=1

    rm /tmp/cifar-10-binary.tar.gz
fi