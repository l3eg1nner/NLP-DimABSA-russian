# Сверка ST1 с обязательным ZIP

Байты архива `nlp-project-DimABSA-exp-llm-ensemble.zip` проверены. SHA-256 `f35041e4d8596628e3e22e35a1e701fa3771062d55eaf6245a41d802e31a555a`.

## Что содержится в архиве

В `experiments/02_reproduce_mistral_st2/notebook.ipynb` и `experiments/03_train_only_st2/notebook.ipynb` отсутствует GitHub URL командного проекта. Оба используют `REPO_DIR = "/content/drive/MyDrive/Colab-Notebooks/nlp-project-DimABSA"`, вызывают `drive.mount("/content/drive")` и копируют код на локальный диск. URL официальных данных в `src/llm_sft/runner.py` принадлежит DimABSA2026 и не является URL командного репозитория.

Обе тетради читают `userdata.get("YANDEX_DISK_TOKEN")`. Корень `YADISK_DIR = "nlp-project-DimABSA"`. `RunConfig.remote_root` собирает `<yadisk_dir>/<experiment>/<run_name>`. `YaDiskStore(token, cfg.remote_root)` проверяет доступ методом `self_check`. `runner.save_results` сначала предлагает скачать ZIP, затем загружает его методом `upload_file` и проверяет состояние на Диске.

Ветвь содержит `experiments/01_published_outputs`, `02_reproduce_mistral_st2`, `03_train_only_st2`, `04_agreement_ensemble`, общий `experiments/log.md`, а также `src/llm_sft`, `src/dimabsa`, `src/yadisk_store.py`, `tests/llm_sft` и `research`.

## Прямая адаптация тетрадей

| ST1 | Исходный ноутбук | Последовательность |
|---|---|---|
| 01 · TeleAI | Эталон 02 | Конфигурация → код → GPU и Диск → uv и данные → TRAIN/VAL → DEV → официальный TEST → выгрузка → график TRAIN |
| 02 · Arousal | Эталон 02 | Та же форма, с проверкой завершённого 01 вместо нового обучения |
| 03 · Backbone | Эталон 03 | Конфигурация → код → GPU и Диск → uv и данные → `runner.run_all` |
| 04 · Состав TRAIN | Эталон 03 | Та же пакетная форма с зависимостью от 03 |
| 05 · Ансамбль | Эталон 03 | Та же пакетная форма с шестью адаптерами |
| 06 · Методы | Эталон 03 | Та же пакетная форма с четырьмя фиксированными бюджетами |

Оригинальные кодовые ячейки соответствуют индексам 2, 4, 6, 7 и 9 в обеих тетрадях. 01–02 сохраняют фазовые ячейки 11, 13, 15 и 17 исходной тетради 02. 03–06 сохраняют пакетную ячейку 11 исходной тетради 03. Исторические графики ST2 и сохранённые выводы заменены диагностикой ST1. Исследовательские материалы и история прошлых запусков остаются в резервной ветке и в существующих файлах `research/`.

`src/yadisk_store.py` и `src/llm_sft/supervise.py` побайтно совпадают с ZIP. `runner.py` использует разреженный Git fetch, отдельное окружение uv, контроль процесса, потоковые логи и скачивание ZIP из эталона. Крупные артефакты публикуются через `upload_bundle`, файлы отчёта через `upload_file`. Адаптеры и чекпоинты лежат в `adapter/` и `checkpoints/`. В именах сохраняются этап, ST1, модель или сравнение и сиды.

Кодовая ячейка содержит ветку `exp/st1-llm` и останавливается при отсутствующем URL. Автоматический Run All из чистого Colab зависит от подтверждённого канонического URL и наличия в нём ветки. Хранилище всегда требует `YANDEX_DISK_TOKEN`. Локальные файлы Colab служат рабочими копиями.
