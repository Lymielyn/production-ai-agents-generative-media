"""Run inside the Module 1 container. Pause between pictures for the cancellation demo."""

import importlib.util
import signal
import sys
from pathlib import Path

DATA_MODULE_PATH = Path("/data/code/zoo_animal_batch_inference.py")
APP_MODULE_PATH = Path(__file__).resolve().with_name("zoo_animal_batch_inference.py")


def _load_zoo_module():
    for candidate in (DATA_MODULE_PATH, APP_MODULE_PATH):
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("zoo_animal_batch_inference", candidate)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules["zoo_animal_batch_inference"] = module
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError(
        f"zoo_animal_batch_inference.py not found at {DATA_MODULE_PATH} or {APP_MODULE_PATH}"
    )


_zoo = _load_zoo_module()
draw_illustration = _zoo.draw_illustration
load_animals = _zoo.load_animals
load_image_model = _zoo.load_image_model
write_text = _zoo.write_text


def run(csv_path: Path, output: Path, pause_after: int, order_count: int) -> None:
    """Draw the assigned orders and pause at the cancellation checkpoint."""
    animals = load_animals(order_count, csv_path)
    model = load_image_model()
    for number, animal in enumerate(animals, start=1):
        folder = output / "cards" / animal.order_id
        folder.mkdir(parents=True, exist_ok=True)
        card = write_text(animal)
        (folder / "card.json").write_text(card.model_dump_json(indent=2))
        picture = draw_illustration(model, card.image_prompt)
        picture.save(folder / "illustration.png")
        print(f"Saved {number}/{len(animals)}: {animal.animal_name} ({animal.order_id})", flush=True)
        if number == pause_after:
            print("Paused for the demo. Cancel this Job from the notebook.", flush=True)
            signal.pause()


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))