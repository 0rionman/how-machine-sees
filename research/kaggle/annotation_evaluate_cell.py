# В. Оценка выбранного варианта и сохранение полного архива.
assert ae_best.is_file(), f'Веса не найдены: {ae_best}'
ae_environment = json.loads((ae_run / 'experiment_run.json').read_text())
assert ae_environment['arm'] == AE_ARM
assert ae_environment['protocol_sha256'] == ae_sha(ae_package / 'protocol.json')
ae_eval = ae_root / 'evaluations' / AE_ARM
ae_eval.mkdir(parents=True, exist_ok=True)
ae_model = YOLO(str(ae_best))
try:
    ae_metrics = ae_model.val(data=ae_parameters['data'], imgsz=640, batch=1,
        device=0 if torch.cuda.is_available() else 'cpu', conf=.001, iou=.7,
        max_det=300, augment=False, workers=2, plots=True,
        project=str(ae_eval), name='ap', exist_ok=True)
    ae_ap = dict(map50=float(ae_metrics.box.map50), map50_95=float(ae_metrics.box.map))
    positions = {int(c): i for i, c in enumerate(ae_metrics.box.ap_class_index)}
    for c, name in enumerate(['plane', 'car', 'ship']):
        ae_ap[name + '_ap50'] = float(ae_metrics.box.ap50[positions[c]])
    records = []
    for line in tqdm(Path(ae_parameters['data']).parent.joinpath('val.txt').read_text().splitlines(), desc='Порог 0.30'):
        path = Path(line)
        with Image.open(path) as im:
            width, height = im.size
        gt = threshold_load_gt(path.parent.parent / 'labels' / (path.stem + '.txt'), width, height)
        result = ae_model.predict(str(path), imgsz=640, batch=1, conf=.01, iou=.7,
            max_det=300, rect=True, augment=False, agnostic_nms=False, verbose=False,
            save=False, device=0 if torch.cuda.is_available() else 'cpu')[0]
        pred = []
        for box in result.boxes.cpu():
            xy = np.clip(box.xyxy[0].numpy().astype(float), 0, [width, height] * 2)
            if xy[2] > xy[0] and xy[3] > xy[1]:
                pred.append([int(box.cls.item()), float(box.conf.item()), *xy.tolist()])
        records.append(dict(image=path.name, gt=gt, pred=pred))
    per_class, macro = threshold_scan(records, [.30])
    summary = dict(arm=AE_ARM, validation_images=len(records), **ae_ap,
        **macro.iloc[0].to_dict(), manifest_sha256=ae_protocol['manifest_sha256'],
        pretrained_sha256=ae_protocol['pretrained_sha256'], weights_sha256=ae_sha(ae_best),
        protocol_sha256=ae_sha(ae_package / 'protocol.json'),
        training_environment=ae_environment,
        ultralytics=ultralytics.__version__, torch=torch.__version__)
    (ae_eval / 'summary.json').write_text(json.dumps(summary, indent=2))
    (ae_eval / 'predictions.json').write_text(json.dumps(records))
    per_class.to_csv(ae_eval / 'per_class.csv', index=False)
    display(pd.DataFrame([summary])); display(per_class)
finally:
    del ae_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
ae_export = ae_root / 'exports' / AE_ARM
shutil.copytree(ae_run, ae_export / 'run', dirs_exist_ok=True)
shutil.copytree(ae_eval, ae_export / 'evaluation', dirs_exist_ok=True)
for name in ['protocol.json', 'annotation_experiment_manifest.csv']:
    shutil.copyfile(ae_package / name, ae_export / name)
ae_archive = shutil.make_archive(str(ae_root / f'yolo11s_{AE_ARM}_labels_results'), 'zip', ae_export)
display(FileLink(ae_archive))
print('Скачай архив перед завершением сессии:', ae_archive)
