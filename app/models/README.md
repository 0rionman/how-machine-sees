# Веса моделей

Веса не включены в историю Git. Имена и SHA-256 зафиксированы в `manifest.json`.

Из корня репозитория восстановите их из своих итоговых архивов:

```bash
python scripts/restore_weights.py --yolo-archive /path/yolo11s_updated_labels_results.zip --rtdetr-archive /path/baseline_scene_v1_rtdetr_l_results.zip
```

Скрипт выбирает `run/weights/best.pt`, сверяет SHA-256 и сохраняет только нужные веса. Архивы не распаковываются целиком. Старые веса YOLO scene holdout сюда не подходят.
