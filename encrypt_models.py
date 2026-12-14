import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))

from encryption import encrypt_file
from config import MODEL_KEY


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 encrypt_models.py <input_model_path> <output_enc_path>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    if not os.path.exists(input_path):
        sys.exit(f"Input file not found: {input_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    encrypt_file(input_path, output_path, MODEL_KEY)
    print(f"Done. Encrypted file written to: {output_path}")


if __name__ == "__main__":
    main()
