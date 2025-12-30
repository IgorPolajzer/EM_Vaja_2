import argparse
import pickle
import os
import numpy as np

from collections import Counter
from PIL import Image
from arithmetic_compressor import AECompressor
from arithmetic_compressor.models import StaticModel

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
        if entrophy[i] < threshold:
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

    # Compress all blocks.
    all_quantized = []
    block_strings = []
    for y in range(blocks_y):
        for x in range(blocks_x):
            y_start = y * 8
            y_end = y_start + 8
            x_start = x * 8
            x_end = x_start + 8

            block = padded_image[y_start:y_end, x_start:x_end]
            quantized = compress_block(block, threshold)
            all_quantized.append(quantized)

            block_str = ','.join(map(str, quantized)) + ','
            block_strings.append(block_str)

    # AE dictionary.
    all_chars = ''.join(block_strings)
    freq_dict = Counter(all_chars)

    model = StaticModel(freq_dict)
    coder = AECompressor(model)

    # Compress each block.
    compressed_blocks = []
    block_lengths = []
    for block_str in block_strings:
        compressed = coder.compress(block_str)
        compressed_blocks.append(compressed)
        block_lengths.append(len(block_str))  # Store original string length.

    # Save compressed data
    metadata = {
        'original_shape': (h, w),
        'blocks_shape': (blocks_y, blocks_x),
        'freq_dict': freq_dict,
        'block_lengths': block_lengths
    }

    with open(output_file, 'wb') as f:
        pickle.dump(metadata, f)
        pickle.dump(compressed_blocks, f)


def decompress_image(input_file, output_file):
    with open(input_file, 'rb') as f:
        metadata = pickle.load(f)
        compressed_blocks = pickle.load(f)

    h, w = metadata['original_shape']
    blocks_y, blocks_x = metadata['blocks_shape']
    freq_dict = metadata['freq_dict']
    block_lengths = metadata['block_lengths']

    model = StaticModel(freq_dict)
    coder = AECompressor(model)

    decompressed_image = np.zeros((h, w), dtype=np.float64)

    # Decompress each block
    for idx, compressed in enumerate(compressed_blocks):
        by = idx // blocks_x
        bx = idx % blocks_x

        block_length = block_lengths[idx]
        decompressed_chars = coder.decompress(compressed, block_length)

        # Convert list of chars to string.
        decompressed_str = ''.join(decompressed_chars)

        # Parse string back to integers
        values_str = decompressed_str.rstrip(',')
        if values_str:
            quantized = np.array([int(v) for v in values_str.split(',') if v], dtype=np.int32)
        else:
            quantized = np.zeros(8 * 8, dtype=np.int32)

        # Decompress block
        block = decompress_block(quantized)

        decompressed_image[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8] = block

    # Clamp, to uint8 and save.
    decompressed_image = np.clip(decompressed_image, 0, 255).astype(np.uint8)
    img = Image.fromarray(decompressed_image, mode='L')
    img.save(output_file)


def test():
    images = ["slike_BMP/Baboon.bmp", "slike_BMP/Balloons.bmp", "slike_BMP/Barb.bmp", "slike_BMP/Barbara.bmp","slike_BMP/Bark.bmp", "slike_BMP/Bicycle.bmp", "slike_BMP/Board.bmp", "slike_BMP/Boats.bmp", "slike_BMP/Bridge.bmp", "slike_BMP/Cameraman.bmp"]
    thresholds = [0, 25, 50, 100]

    output_bin_file = "test.bin"
    output_bmp_file = "test.bmp"

    for image in images:
        for threshold in thresholds:
            # Kompresijsko ration.
            compress_image(image, output_bin_file, threshold)
            # decompress_image(output_bin_file, output_bmp_file)

            original_file_size = os.path.getsize(image)
            compressed_file_size = os.path.getsize(output_bin_file)
            compression_ratio = original_file_size / compressed_file_size

            print("Original file size: ", original_file_size)
            print("Compressed file size: ", compressed_file_size)
            print("Compression ration: ", compression_ratio)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Kompresija in dekompresija BMP slik.")
    parser.add_argument('input_file', type=str, help="Pot do vhodne datoteke.")
    parser.add_argument('option', type=str, choices=['c', 'd', 't'], help="Opcija: 'c' za kompresijo, 'd' za dekompresijo, 't' za testni pogon.")
    parser.add_argument('output_file', type=str, help="Pot do izhodne datoteke.")
    parser.add_argument('threshold', type=int, nargs='?', default=128, help="Prag za kompresijo (privzeto: 128).")

    args = parser.parse_args()

    if args.option == 'c':
        compress_image(args.input_file, args.output_file, args.threshold)
    elif args.option == 'd':
        decompress_image(args.input_file, args.output_file)
    else:
        test()

