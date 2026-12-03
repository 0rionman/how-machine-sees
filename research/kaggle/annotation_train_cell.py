# Б. Запускаем последовательно: сначала original, затем updated.
AE_ARM = 'original'  # 'original' или 'updated'
AE_RUN_TRAINING = False  # True запускает выбранное обучение
assert AE_ARM in ['original', 'updated']
assert ultralytics.__version__ == '8.4.212', ultralytics.__version__
ae_run = ae_root / 'runs' / AE_ARM
ae_best = ae_run / 'weights/best.pt'
ae_parameters = dict(ae_protocol['training'])
ae_parameters.update(data=str(ae_root / 'datasets' / AE_ARM / 'data.yaml'),
                     device=0, project=str(ae_root / 'runs'), name=AE_ARM,
                     exist_ok=False, resume=False, save=True, plots=True)
print('Вариант:', AE_ARM)
print('Меняется только TRAIN-разметка. Validation и pretrained одинаковы.')
print('Параметры:', ae_parameters)
if AE_RUN_TRAINING:
    assert torch.cuda.is_available(), 'Включи GPU и повтори подготовку после перезапуска.'
    assert not ae_run.exists(), f'Запуск уже существует: {ae_run}. Оценить его можно ячейкой В.'
    assert ae_sha(ae_pretrained) == ae_protocol['pretrained_sha256']
    ae_model = YOLO(str(ae_pretrained))
    assert len(ae_model.names) == 80, 'Нужны исходные pretrained-веса COCO.'
    ae_environment = dict(arm=AE_ARM, ultralytics=ultralytics.__version__, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0), protocol_sha256=ae_sha(ae_package / 'protocol.json'))
    try:
        ae_model.train(**ae_parameters)
    finally:
        del ae_model
        gc.collect()
        torch.cuda.empty_cache()
        if ae_run.exists():
            shutil.copyfile(ae_package / 'protocol.json', ae_run / 'experiment_protocol.json')
            (ae_run / 'experiment_run.json').write_text(json.dumps(ae_environment, indent=2))
            archive = shutil.make_archive(str(ae_root / f'{AE_ARM}_training_results'), 'zip', ae_run)
            print('Архив обучения:', archive)
else:
    print('Проверка настроек завершена. Для запуска: AE_RUN_TRAINING=True.')
