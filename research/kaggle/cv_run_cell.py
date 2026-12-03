# 2.8 Б. Один запуск — одна модель и один фолд.
CV_MODEL = 'YOLO11s'  # затем 'RT-DETR-L'
CV_FOLD = 0          # затем 1, затем 2
CV_RUN_TRAINING = False  # для запуска выбранного обучения заменить на True

assert CV_MODEL in ['YOLO11s','RT-DETR-L'] and CV_FOLD in [0,1,2]
assert 'cv_root' in globals(), 'Сначала выполни ячейку А'
cv_slug='yolo11s' if CV_MODEL=='YOLO11s' else 'rtdetr_l'
cv_threshold=.30 if cv_slug=='yolo11s' else .50
cv_run=cv_root/'runs'/f'{cv_slug}_fold_{CV_FOLD}'
cv_best=cv_run/'weights/best.pt'
cv_constructor=YOLO if cv_slug=='yolo11s' else RTDETR
cv_config=yaml.safe_load((cv_package/f'{cv_slug}_args.yaml').read_text())
cv_keys=['epochs','patience','batch','optimizer','seed','deterministic','lr0','lrf','momentum',
         'weight_decay','warmup_epochs','warmup_momentum','warmup_bias_lr','nbs','cos_lr',
         'hsv_h','hsv_s','hsv_v','degrees','translate','scale','shear','perspective',
         'flipud','fliplr','mosaic','mixup','close_mosaic','amp','freeze']
cv_args={k:cv_config[k] for k in cv_keys if k in cv_config}
cv_args.update(data=str(cv_root/f'fold_{CV_FOLD}/original.yaml'),epochs=40,imgsz=640,device=0,
               workers=2,cache=False,project=str(cv_run.parent),name=cv_run.name,
               exist_ok=False,resume=False,plots=True,save=True)
print('Выбрано:',CV_MODEL,'фолд',CV_FOLD,'порог оценки',cv_threshold)
print('Валидация для best.pt: исходные labels; итоговая оценка: labels Дениса.')
print('Параметры:',cv_args)
if CV_RUN_TRAINING:
    assert torch.cuda.is_available(), 'Включи GPU до начала сессии'
    assert not cv_run.exists(), 'Этот запуск уже существует. Не перезаписываем; сначала проверь/сохрани его.'
    gc.collect();torch.cuda.empty_cache()
    # Всегда исходные pretrained, никогда best.pt предыдущего фолда.
    cv_model=cv_constructor('yolo11s.pt' if cv_slug=='yolo11s' else 'rtdetr-l.pt')
    try:
        cv_model.train(**cv_args)
        assert Path(cv_model.trainer.save_dir)==cv_run
    finally:
        if cv_run.exists():
            cv_partial=shutil.make_archive(str(cv_root/f'{cv_slug}_fold_{CV_FOLD}_training'),'zip',root_dir=cv_run)
            print('Архив обучения (при прерывании может быть неполным):',cv_partial)
            display(FileLink(cv_partial))
        del cv_model;gc.collect();torch.cuda.empty_cache()
else:
    print('Подготовка проверена. Для обучения поставь CV_RUN_TRAINING=True и запусти эту ячейку.')
