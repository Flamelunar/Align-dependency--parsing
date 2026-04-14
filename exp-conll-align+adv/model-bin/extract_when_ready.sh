#!/bin/bash

# Wait for downloads to complete and extract
cd /home16T/ljj/2-biaffine-alignadv-1paper/exp-conll-align+adv/model-bin

echo "Waiting for cc.zh.300.bin.gz to complete download..."
while ! [ -f cc.zh.300.bin.gz ] || lsof cc.zh.300.bin.gz 2>/dev/null | grep -q wget; do
    sleep 10
done

echo "Extracting cc.zh.300.bin.gz..."
gunzip -f cc.zh.300.bin.gz
echo "cc.zh.300.bin extracted successfully"

echo "Waiting for cc.vi.300.bin.gz to complete download..."
while ! [ -f cc.vi.300.bin.gz ] || lsof cc.vi.300.bin.gz 2>/dev/null | grep -q wget; do
    sleep 10
done

echo "Extracting cc.vi.300.bin.gz..."
gunzip -f cc.vi.300.bin.gz
echo "cc.vi.300.bin extracted successfully"

echo "All files downloaded and extracted!"
