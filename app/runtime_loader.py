import os
import atexit

from encryption import decrypt_file

# tmpfs (RAM-backed) location -- never /tmp on disk-backed systems.
# Most Linux systems mount /dev/shm as tmpfs by default; confirm with `mount | grep shm`.
TMPFS_DIR = "/dev/shm/gdd_secure"

_active_temp_paths = []


def _cleanup_temp_files():
    """Best-effort cleanup of any decrypted engine files left behind on exit."""
    for path in _active_temp_paths:
        try:
            if os.path.exists(path):
                os.remove(path)
                print(f"Removed decrypted temp file: {path}")
        except Exception as e:
            print(f"Cleanup warning for {path}: {e}")


atexit.register(_cleanup_temp_files)


def load_encrypted_engine(enc_path, key, filename="model.engine"):
    """
    Decrypts an .engine.enc file into a tmpfs (RAM-backed) location and
    returns the plaintext path for DeepStream's nvinfer plugin to load.

    IMPORTANT: unlike a Python `YOLO(path)` call which loads the model
    immediately and lets you delete the file right after, DeepStream's
    nvinfer plugin reads the engine file path from a config file and
    deserializes it lazily when the GStreamer pipeline transitions to
    PLAYING. The temp file must still exist at that point -- do not delete
    it immediately after this function returns. Call
    `cleanup_after_pipeline_loaded()` once your pipeline confirms the
    engine deserialized (e.g. after seeing "deserialized trt engine from"
    in the nvinfer log, or after Gst.State.PLAYING is reached).
    """
    os.makedirs(TMPFS_DIR, exist_ok=True, mode=0o700)

    decrypted_bytes = decrypt_file(enc_path, key)

    temp_path = os.path.join(TMPFS_DIR, filename)

    # write with restrictive permissions, RAM-backed directory only
    fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(decrypted_bytes)

    _active_temp_paths.append(temp_path)

    print(f"Decrypted engine staged at: {temp_path}")

    return temp_path


def cleanup_after_pipeline_loaded(temp_path):
    """
    Call this explicitly once you've confirmed nvinfer has deserialized
    the engine (see note above). Removes the plaintext file from tmpfs.
    """
    try:
        if os.path.exists(temp_path):
            os.remove(temp_path)
            if temp_path in _active_temp_paths:
                _active_temp_paths.remove(temp_path)
            print(f"Removed decrypted temp file after load: {temp_path}")
    except Exception as e:
        print(f"Warning: could not remove {temp_path}: {e}")