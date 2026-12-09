# DimABSA ST1 в Colab

| Ноутбук | Входные завершённые запуски |
|---|---|
| [01 · Бейзлайн TeleAI](st1_01_teleai_baseline.ipynb) | Датасет и Qwen2.5-7B |
| [02 · Калибровка arousal](st1_02_arousal_calibration.ipynb) | Run ID этапа 01. Достаточно CPU |
| [03 · Сравнение backbone](st1_03_backbone_comparison.ipynb) | Датасет и обе версии Qwen |
| [04 · Состав TRAIN](st1_04_data_composition.ipynb) | Run ID этапа 03 |
| [05 · Два ансамбля](st1_05_final_ensemble.ipynb) | Run ID этапа 04. Для повторного ансамбля после сравнения методов также Run ID этапа 06 |
| [06 · Голова и генерация](st1_06_regression_vs_generation.ipynb) | Run ID этапа 04 |

Укажите HTTPS URL своего форка, `REPO_REF`, желательно `EXPECTED_COMMIT`, а также Run ID и хранилище в первой ячейке. Затем нажмите **Run all**. Сценарий `full` проходит TRAIN → VAL → DEV → TEST и сохраняет официальный RMSE и PCC. В `smoke` обучение ограничено, блок TEST выводит статус пропуска.

Для приватного GitHub создайте Colab Secret `GITHUB_TOKEN` с правом чтения репозитория. Для Яндекс Диска используйте собственный rclone remote с правом записи и Colab Secret `RCLONE_CONFIG`. Дополнительные детали приведены в [инструкции запуска](../research/st1_llm/RUNBOOK.md).
