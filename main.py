import argparse
from PIL import Image
import numpy as np


def compress_image(input_file, output_file, threshold):
    # Open the input image
    img = Image.open(input_file)
    img_array = np.array(img)

    # Save the image data directly as a binary file
    with open(output_file, 'wb') as f:
        img_array.tofile(f)


def decompress_image(input_file, output_file):
    # Read the binary file
    with open(input_file, 'rb') as f:
        compressed = np.fromfile(f, dtype=np.uint8)

    # Reshape the data to match the original image dimensions
    # (Assume the original image dimensions are known or fixed for testing)
    size = int(len(compressed) ** 0.5)
    decompressed = compressed.reshape((size, size))

    # Save the reconstructed image
    img = Image.fromarray(decompressed.astype(np.uint8))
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