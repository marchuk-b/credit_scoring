import shutil

import kagglehub

from . import config as C


DATASET = "parisrohan/credit-score-classification"


def download_dataset():
    # Якщо обидва файли вже є, нічого не завантажуємо
    if C.TRAIN_CSV.exists() and C.TEST_CSV.exists():
        print("Датасет вже завантажений.")
        return

    print("Завантаження датасету з Kaggle...")

    dataset_path = kagglehub.dataset_download(DATASET)

    C.DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Знаходимо та копіюємо CSV-файли
    for filename in ("train.csv", "test.csv"):
        source = next(
            (p for p in __import__("pathlib").Path(dataset_path).rglob(filename)),
            None
        )

        if source is None:
            raise FileNotFoundError(
                f"Файл {filename} не знайдено в завантаженому датасеті."
            )

        destination = C.DATA_DIR / filename
        shutil.copy2(source, destination)

        print(f"Збережено: {destination}")

    print("Завантаження завершено!")