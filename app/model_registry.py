import os


ENCRYPTED_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "encrypted_models"
)

MODEL_REGISTRY = {
    "garment": {
        "task": "detect",
        "encrypted_engine_path": os.path.join(
            ENCRYPTED_MODELS_DIR,
            "garment_960_45.engine.enc"
        ),
        "decrypted_filename": "garment_960_45.engine",
        "class_labels": {
            0: "Hole",
            1: "Tear",
            2: "Loose_Thread",
            3: "Weaving_Defect",
            4: "Broken_Button",
            5: "Stain",
            6: "Broken_stitch"
        }
    },
    "shoe": {
        "task": "segment",
        "encrypted_engine_path": os.path.join(
            ENCRYPTED_MODELS_DIR,
            "shoes_960_46.engine.enc"
        ),
        "decrypted_filename": "shoes_960_46.engine",
        "class_labels": {
            0: "Dent",
            1: "Air bubble",
            2: "Scratch",
            3: "Upper_midsole_bonding"
        }
    }
}

DEFAULT_MODEL = "garment"
DEFAULT_GRID = {
    "rows": 3,
    "columns": 3
}


def resolve_model_selection(selection):

    if not isinstance(selection, dict):
        raise ValueError("model selection must be an object")

    model_id = selection.get("model")
    if not isinstance(model_id, str) or model_id not in MODEL_REGISTRY:
        raise ValueError(
            f"model must be one of: {', '.join(MODEL_REGISTRY)}"
        )

    task = MODEL_REGISTRY[model_id]["task"]
    requested_task = selection.get("task", task)
    if requested_task != task:
        raise ValueError(
            f"model '{model_id}' requires task '{task}'"
        )

    return {
        "model": model_id,
        "task": task
    }
