import argparse
import math

from PIL import Image
import numpy as np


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


def decompress_block(block, threshold):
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

    entrophy = np.array([])

    for y in range(blocks_y):
        for x in range(blocks_x):
            y_start = y * 8
            y_end = y_start + 8
            x_start = x * 8
            x_end = x_start + 8

            block = padded_image[y_start:y_end, x_start:x_end]
            block_entrophy = compress_block(block, threshold)
            entrophy = np.append(entrophy, block_entrophy)

    # TODO Encode entrophy with AE

    # Save the entrophy directly as a binary file
    with open(output_file, 'wb') as f:
        np.save(f, entrophy)


def decompress_image(input_file, output_file, threshold):
    # Read compressed entropy
    with open(input_file, 'rb') as f:
        compressed = np.load(f)

    assert len(compressed) % 64 == 0

    num_blocks = len(compressed) // 64
    blocks_per_side = int(math.sqrt(num_blocks))
    assert blocks_per_side * blocks_per_side == num_blocks

    dim = blocks_per_side * 8
    decompressed_image = np.zeros((dim, dim), dtype=np.float64)

    idx = 0
    for by in range(blocks_per_side):
        for bx in range(blocks_per_side):
            block_array = compressed[idx:idx + 64]
            idx += 64

            decompressed_block = decompress_block(block_array, threshold)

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
        decompress_image(args.input_file, args.output_file, args.threshold)
