import argparse
import os
import zlib
from math import log10, sqrt

import numpy as np
import cv2
import matplotlib.pyplot as plt

from PIL import Image


def matrix_to_entrophy(mat):
    array = []
    n = len(mat)
    m = len(mat[0])
    row = 0
    col = 0
    row_inc = False
    mn = min(m, n)

    for length in range(1, mn + 1):
        for i in range(length):
            array.append(mat[row][col])

            if i + 1 == length:
                break

            if row_inc:
                row += 1
                col -= 1
            else:
                row -= 1
                col += 1

        if length == mn:
            break

        if row_inc:
            row += 1
            row_inc = False
        else:
            col += 1
            row_inc = True

    if row == 0:
        if col == m - 1:
            row += 1
        else:
            col += 1
        row_inc = True
    else:
        if row == n - 1:
            col += 1
        else:
            row += 1
        row_inc = False

    MAX = max(m, n) - 1
    for diag in range(MAX, 0, -1):
        length = mn if diag > mn else diag
        for i in range(length):
            array.append(mat[row][col])
            if i + 1 == length:
                break

            if row_inc:
                row += 1
                col -= 1
            else:
                col += 1
                row -= 1

        if row == 0 or col == m - 1:
            if col == m - 1:
                row += 1
            else:
                col += 1
            row_inc = True
        elif col == 0 or row == n - 1:
            if row == n - 1:
                col += 1
            else:
                row += 1
            row_inc = False

    return array


def entrophy_to_matrix(array, n, m):
    mat = np.zeros((n, m))

    row = 0
    col = 0
    idx = 0
    row_inc = False

    mn = min(m, n)

    for length in range(1, mn + 1):
        for i in range(length):
            mat[row][col] = array[idx]
            idx += 1

            if i + 1 == length:
                break

            if row_inc:
                row += 1
                col -= 1
            else:
                row -= 1
                col += 1

        if length == mn:
            break

        if row_inc:
            row += 1
            row_inc = False
        else:
            col += 1
            row_inc = True

    if row == 0:
        if col == m - 1:
            row += 1
        else:
            col += 1
        row_inc = True
    else:
        if row == n - 1:
            col += 1
        else:
            row += 1
        row_inc = False

    MAX = max(m, n) - 1
    for diag in range(MAX, 0, -1):
        length = mn if diag > mn else diag
        for i in range(length):
            mat[row][col] = array[idx]
            idx += 1

            if i + 1 == length:
                break

            if row_inc:
                row += 1
                col -= 1
            else:
                col += 1
                row -= 1

        if row == 0 or col == m - 1:
            if col == m - 1:
                row += 1
            else:
                col += 1
            row_inc = True
        elif col == 0 or row == n - 1:
            if row == n - 1:
                col += 1
            else:
                row += 1
            row_inc = False

    return mat


def compress_block(block, threshold):
    H = np.array([
        [np.sqrt(8 / 64), np.sqrt(8 / 64), 1 / 2, 0, np.sqrt(2 / 4), 0, 0, 0],
        [np.sqrt(8 / 64), np.sqrt(8 / 64), 1 / 2, 0, -np.sqrt(2 / 4), 0, 0, 0],
        [np.sqrt(8 / 64), np.sqrt(8 / 64), -1 / 2, 0, 0, np.sqrt(2 / 4), 0, 0],
        [np.sqrt(8 / 64), np.sqrt(8 / 64), -1 / 2, 0, 0, -np.sqrt(2 / 4), 0, 0],
        [np.sqrt(8 / 64), -np.sqrt(8 / 64), 0, 1 / 2, 0, 0, np.sqrt(2 / 4), 0],
        [np.sqrt(8 / 64), -np.sqrt(8 / 64), 0, 1 / 2, 0, 0, -np.sqrt(2 / 4), 0],
        [np.sqrt(8 / 64), -np.sqrt(8 / 64), 0, -1 / 2, 0, 0, 0, np.sqrt(2 / 4)],
        [np.sqrt(8 / 64), -np.sqrt(8 / 64), 0, -1 / 2, 0, 0, 0, -np.sqrt(2 / 4)]
    ])

    C = H.T @ block @ H
    entrophy = matrix_to_entrophy(C)

    # Apply threshold
    for i in range(len(entrophy)):
        if abs(entrophy[i]) < threshold:
            entrophy[i] = 0

    # Quantize to entrophies to int (scale factor = 10).
    quantized = np.round(np.array(entrophy) * 10).astype(np.int32)

    return quantized


def decompress_block(quantized_block):
    H = np.array([
        [np.sqrt(8 / 64), np.sqrt(8 / 64), 1 / 2, 0, np.sqrt(2 / 4), 0, 0, 0],
        [np.sqrt(8 / 64), np.sqrt(8 / 64), 1 / 2, 0, -np.sqrt(2 / 4), 0, 0, 0],
        [np.sqrt(8 / 64), np.sqrt(8 / 64), -1 / 2, 0, 0, np.sqrt(2 / 4), 0, 0],
        [np.sqrt(8 / 64), np.sqrt(8 / 64), -1 / 2, 0, 0, -np.sqrt(2 / 4), 0, 0],
        [np.sqrt(8 / 64), -np.sqrt(8 / 64), 0, 1 / 2, 0, 0, np.sqrt(2 / 4), 0],
        [np.sqrt(8 / 64), -np.sqrt(8 / 64), 0, 1 / 2, 0, 0, -np.sqrt(2 / 4), 0],
        [np.sqrt(8 / 64), -np.sqrt(8 / 64), 0, -1 / 2, 0, 0, 0, np.sqrt(2 / 4)],
        [np.sqrt(8 / 64), -np.sqrt(8 / 64), 0, -1 / 2, 0, 0, 0, -np.sqrt(2 / 4)]
    ])

    # Dequantize entrophies (scale factor = 10).
    dequantized = quantized_block / 10.0

    matrix = entrophy_to_matrix(dequantized, 8, 8)

    C = H @ matrix @ H.T

    return C


def compress_image(input_file, output_file, threshold):
    # Open the input image
    img = Image.open(input_file)
    img_array = np.array(img)

    h, w = img_array.shape
    pad_y = (8 - (h % 8)) % 8
    pad_x = (8 - (w % 8)) % 8
    padded_image = np.pad(img_array, pad_width=((0, pad_y if pad_y != 0 else 0),
                                                (0, pad_x if pad_x != 0 else 0)), mode='constant')

    h, w = padded_image.shape
    assert h % 8 == 0 and w % 8 == 0

    blocks_y = h // 8
    blocks_x = w // 8

    # Compress all blocks
    all_coefficients = []
    for y in range(blocks_y):
        for x in range(blocks_x):
            y_start = y * 8
            y_end = y_start + 8
            x_start = x * 8
            x_end = x_start + 8

            block = padded_image[y_start:y_end, x_start:x_end]
            quantized = compress_block(block, threshold)
            all_coefficients.extend(quantized)

    # Compress with zlib
    coeffs_array = np.array(all_coefficients, dtype=np.int32)
    coeffs_bytes = coeffs_array.tobytes()
    compressed_data = zlib.compress(coeffs_bytes, level=9)

    # Save compressed data
    with open(output_file, 'wb') as f:
        # Write header
        f.write(h.to_bytes(4, 'little'))
        f.write(w.to_bytes(4, 'little'))
        f.write(blocks_y.to_bytes(4, 'little'))
        f.write(blocks_x.to_bytes(4, 'little'))

        # Write compressed data its size
        f.write(len(compressed_data).to_bytes(4, 'little'))
        f.write(compressed_data)


def decompress_image(input_file, output_file):
    with open(input_file, 'rb') as f:
        # Read header
        h = int.from_bytes(f.read(4), 'little')
        w = int.from_bytes(f.read(4), 'little')
        blocks_y = int.from_bytes(f.read(4), 'little')
        blocks_x = int.from_bytes(f.read(4), 'little')

        # Read compressed data
        compressed_size = int.from_bytes(f.read(4), 'little')
        compressed_data = f.read(compressed_size)

    # Decompress with zlib
    coeffs_bytes = zlib.decompress(compressed_data)
    coeffs_array = np.frombuffer(coeffs_bytes, dtype=np.int32)

    decompressed_image = np.zeros((h, w), dtype=np.float64)

    # Decompress each block
    for idx in range(blocks_y * blocks_x):
        by = idx // blocks_x
        bx = idx % blocks_x

        # Extract 64 (8 * 8) coefficients for this block
        start_idx = idx * 64
        end_idx = start_idx + 64
        quantized = coeffs_array[start_idx:end_idx]

        # Decompress block
        block = decompress_block(quantized)

        decompressed_image[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8] = block

    # Clamp, to uint8 and save.
    decompressed_image = np.clip(decompressed_image, 0, 255).astype(np.uint8)
    img = Image.fromarray(decompressed_image, mode='L')
    img.save(output_file)


def psnr(original, compressed):
    original = cv2.imread(original)
    compressed = cv2.imread(compressed, 1)

    mse = np.mean((original - compressed) ** 2)
    if (mse == 0):
        return 100

    max_pixel = 255.0
    psnr = 20 * log10(max_pixel / sqrt(mse))
    return psnr


def calculate_blockiness(image):
    image = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    M, N = image.shape

    B = 0

    for i in range(1, (M - 1) // 8 + 1):
        row = 8*i - 1
        for j in range(N):
            B += abs(int(image[row, j]) - int(image[row + 1, j]))

    for j in range(1, (N - 1) // 8 + 1):
        col = 8*j - 1
        for i in range(M):
            B += abs(int(image[i, col]) - int(image[i, col + 1]))

    return B


def shannon_entrophy(image):
    image = cv2.imread(image, cv2.IMREAD_GRAYSCALE)

    marg = np.histogramdd(np.ravel(image), bins=256)[0] / image.size
    marg = list(filter(lambda p: p > 0, np.ravel(marg)))
    return -np.sum(np.multiply(marg, np.log2(marg)))


def test():
    images = ["slike_BMP/Baboon.bmp", "slike_BMP/Balloons.bmp", "slike_BMP/Barb.bmp", "slike_BMP/Barbara.bmp",
              "slike_BMP/Bark.bmp", "slike_BMP/Bicycle.bmp", "slike_BMP/Board.bmp", "slike_BMP/Boats.bmp",
              "slike_BMP/Bridge.bmp", "slike_BMP/Cameraman.bmp"]
    thresholds = [0, 25, 50, 100]

    output_bin_file = "test.bin"
    output_bmp_file = "test.bmp"

    # Store results for plotting
    results = {}

    for image in images:
        image_name = os.path.basename(image).replace('.bmp', '')
        results[image_name] = {'thresholds': [], 'ratios': [], 'psnr': [], 'blockiness': [], 'shannon': []}

        for threshold in thresholds:
            compress_image(image, output_bin_file, threshold)
            decompress_image(output_bin_file, output_bmp_file)

            bmp_file_size = os.path.getsize(image)
            compressed_file_size = os.path.getsize(output_bin_file)

            compression_ratio = bmp_file_size / compressed_file_size

            # Shannon entrophy.
            original_shannon_ent = shannon_entrophy(image)
            compressed_shannon_ent = shannon_entrophy(output_bmp_file)
            shannon_en_ratio = original_shannon_ent / compressed_shannon_ent

            # Blockiness
            original_blockiness = calculate_blockiness(image)
            compressed_blockiness = calculate_blockiness(output_bmp_file)
            blockiness_ratio = original_blockiness / compressed_blockiness

            results[image_name]['thresholds'].append(threshold)
            results[image_name]['ratios'].append(compression_ratio)
            results[image_name]['psnr'].append(psnr(image, output_bmp_file))
            results[image_name]['blockiness'].append(blockiness_ratio)
            results[image_name]['shannon'].append(shannon_en_ratio)


    # Compression ratio plot.
    plt.figure(figsize=(12, 8))

    for image_name, data in results.items():
        plt.plot(data['ratios'], data['thresholds'], marker='o', label=image_name, linewidth=2)

    plt.xlabel('Kompresijsko razmerje', fontsize=12)
    plt.ylabel('Prag', fontsize=12)
    plt.title('Kompresijsko razmerje glede na prag', fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.show()

    # PSNR plot.
    plt.figure(figsize=(12, 8))

    for image_name, data in results.items():
        plt.plot(data['psnr'], data['thresholds'], marker='o', label=image_name, linewidth=2)

    plt.xlabel('PSNR', fontsize=12)
    plt.ylabel('Prag', fontsize=12)
    plt.title('PSNR metrika med originalno in kompresiranosliko glede na prag', fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.show()

    # Blockiness plot.
    plt.figure(figsize=(12, 8))

    for image_name, data in results.items():
        plt.plot(data['blockiness'], data['thresholds'], marker='o', label=image_name, linewidth=2)

    plt.xlabel('Razmerje blokovnosti', fontsize=12)
    plt.ylabel('Prag', fontsize=12)
    plt.title('Blokovnost med originalno in kompresirano sliko glede na prag', fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.show()

    # Shannone entrophy plot.
    plt.figure(figsize=(12, 8))

    for image_name, data in results.items():
        plt.plot(data['shannon'], data['thresholds'], marker='o', label=image_name, linewidth=2)

    plt.xlabel('Razmerje shannonovih entropij', fontsize=12)
    plt.ylabel('Prag', fontsize=12)
    plt.title('Shannonova entropija med originalno in kompresirano sliko glede na prag', fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Kompresija in dekompresija BMP slik.")
    parser.add_argument('input_file', type=str, help="Pot do vhodne datoteke.")
    parser.add_argument('option', type=str, choices=['c', 'd', 't'],
                        help="Opcija: 'c' za kompresijo, 'd' za dekompresijo, 't' za testni pogon.")
    parser.add_argument('output_file', type=str, help="Pot do izhodne datoteke.")
    parser.add_argument('threshold', type=int, nargs='?', default=128, help="Prag za kompresijo (privzeto: 128).")

    args = parser.parse_args()

    if args.option == 'c':
        compress_image(args.input_file, args.output_file, args.threshold)
    elif args.option == 'd':
        decompress_image(args.input_file, args.output_file)
    else:
        test()
