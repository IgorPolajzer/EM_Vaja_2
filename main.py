import argparse
import pickle
from collections import Counter

import numpy as np

from PIL import Image
from arithmetic_compressor import AECompressor
from arithmetic_compressor.models import StaticModel


def matrix_to_entrophy(mat):
    array = np.array([])

    n = len(mat)
    m = len(mat[0])
    row = 0
    col = 0

    row_inc = False

    mn = min(m, n)
    for length in range(1, mn + 1):
        for i in range(length):
            array = np.append(array, mat[row][col])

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
            array = np.append(array, mat[row][col])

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
    idx = 0  # Index for the input array

    row_inc = False

    mn = min(m, n)

    # First phase: growing diagonals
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

    # Transition between phases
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

    # Second phase: shrinking diagonals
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
    # Haar transform.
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

    for i in range(len(entrophy)):
        if entrophy[i] < threshold:
            entrophy[i] = 0

    return entrophy


def decompress_block(block):
    # Haar transform.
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

    matrix = entrophy_to_matrix(block, 8, 8)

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

    entrophies = np.empty((blocks_y, blocks_x), dtype=object)

    for y in range(blocks_y):
        for x in range(blocks_x):
            y_start = y * 8
            y_end = y_start + 8
            x_start = x * 8
            x_end = x_start + 8

            block = padded_image[y_start:y_end, x_start:x_end]
            block_entrophy = compress_block(block, threshold)
            entrophies[y, x] = block_entrophy

    # Flatter all blocks to get AE dictonary values.
    all_values = np.array([])
    for block_entrophy in entrophies:
        all_values = np.append(all_values, np.concatenate(block_entrophy))

    # Calculate all unique values and their probabilities.
    unique_numbers, counts = np.unique(all_values, return_counts=True)
    unique_numbers_str = ";".join(map(str, unique_numbers))
    global_dict = dict(Counter(unique_numbers_str))

    model = StaticModel(global_dict)
    coder = AECompressor(model)

    # Compress each block with the same coder
    for by in range(blocks_y):
        for bx in range(blocks_x):
            ent_block = entrophies[by, bx]
            ent_block_str = ";".join(map(str, ent_block)) + ";"

            compressed_block = coder.compress(ent_block_str)
            entrophies[by, bx] = compressed_block

    # Save the entrophy directly as a binary file
    with open(output_file, 'wb') as f:
        pickle.dump(global_dict, f)
        pickle.dump(entrophies, f)


def decompress_image(input_file, output_file):
    # Load compressed entropy
    with open(input_file, 'rb') as f:
        dictionary = pickle.load(f)
        compressed = pickle.load(f)


    blocks_y, blocks_x = compressed.shape

    image_height = blocks_y * 8
    image_width = blocks_x * 8

    decompressed_image = np.zeros((image_height, image_width), dtype=np.float64)

    model = StaticModel(dictionary)
    coder = AECompressor(model)

    for by in range(blocks_y):
        for bx in range(blocks_x):
            compressed_block = compressed[by, bx]

            # Decompress the block
            decoded_str = "".join(map(str, (coder.decompress(compressed_block, blocks_y * blocks_x))))

            # Convert the decoded string back to a list of floats
            decoded_block = map(float, decoded_str.split(";"))

            # Reconstruct the block matrix
            decompressed_block = decompress_block(decoded_block)

            # Place the decompressed block in the image
            y0 = by * 8
            y1 = y0 + 8
            x0 = bx * 8
            x1 = x0 + 8

            decompressed_image[y0:y1, x0:x1] = decompressed_block

            # Clamp and save
        decompressed_image = np.clip(decompressed_image, 0, 255).astype(np.uint8)
        img = Image.fromarray(decompressed_image)
        img.save(output_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Kompresija in dekompresija BMP slik.")
    parser.add_argument('input_file', type=str, help="Pot do vhodne datoteke.")
    parser.add_argument('option', type=str, choices=['c', 'd'], help="Opcija: 'c' za kompresijo, 'd' za dekompresijo.")
    parser.add_argument('output_file', type=str, help="Pot do izhodne datoteke.")
    parser.add_argument('threshold', type=int, nargs='?', default=128, help="Prag za kompresijo (privzeto: 128).")

    args = parser.parse_args()

    if args.option == 'c':
        compress_image(args.input_file, args.output_file, args.threshold)
    elif args.option == 'd':
        decompress_image(args.input_file, args.output_file)
