from cryptography.fernet import Fernet, InvalidToken


def encrypt_file(input_path, output_path, key):
    """
    Reads a plaintext model file and writes an encrypted .enc version.
    Used offline, one time, via encrypt_models.py -- never at runtime on the edge device.
    """
    fernet = Fernet(key)

    with open(input_path, "rb") as f:
        data = f.read()

    encrypted = fernet.encrypt(data)

    with open(output_path, "wb") as f:
        f.write(encrypted)

    print(f"Encrypted: {input_path} -> {output_path}")


def decrypt_file(input_path, key):
    """
    Reads an encrypted .enc file and returns the decrypted raw bytes.
    Called only at runtime on the edge device, never writes plaintext itself.
    """
    fernet = Fernet(key)

    with open(input_path, "rb") as f:
        encrypted = f.read()

    try:
        return fernet.decrypt(encrypted)
    except InvalidToken:
        raise RuntimeError(
            f"Failed to decrypt {input_path}. "
            "Wrong MODEL_KEY, or the file was tampered with/corrupted."
        )