# 2.8 В. Оценка выбранной модели/фолда и архивирование.
# Перед запуском оценки должны быть выполнены определения в ячейке Б.
assert cv_best.is_file(),f'Нет весов выбранного запуска: {cv_best}'
cv_eval_data=cv_root/f'fold_{CV_FOLD}/denis.yaml'
cv_eval_dir=cv_root/'evaluations'/f'{cv_slug}_fold_{CV_FOLD}'
cv_eval_dir.mkdir(parents=True,exist_ok=True)
cv_model=cv_constructor(str(cv_best))
try:
    cv_metrics=cv_model.val(data=str(cv_eval_data),split='val',imgsz=640,batch=1,
                           device=0 if torch.cuda.is_available() else 'cpu',conf=.001,iou=.7,
                           max_det=300,augment=False,workers=2,plots=True,
                           project=str(cv_eval_dir),name='ap',exist_ok=True)
    cv_ap=dict(map50=float(cv_metrics.box.map50),map50_95=float(cv_metrics.box.map))
    cv_positions={int(c):i for i,c in enumerate(cv_metrics.box.ap_class_index)}
    for c,name in enumerate(['plane','car','ship']):
        cv_ap[name+'_ap50']=float(cv_metrics.box.ap50[cv_positions[c]])
    cv_records=[]
    cv_val_paths=[Path(s) for s in (cv_root/f'fold_{CV_FOLD}/val_denis.txt').read_text().splitlines()]
    for path in tqdm(cv_val_paths,desc='Фиксированный рабочий порог'):
        with Image.open(path) as im:width,height=im.size
        gt=threshold_load_gt(path.parent.parent/'labels'/(path.stem+'.txt'),width,height)
        result=cv_model.predict(str(path),imgsz=640,batch=1,conf=.01,iou=.7,max_det=300,
                                rect=True,augment=False,agnostic_nms=False,verbose=False,
                                save=False,device=0 if torch.cuda.is_available() else 'cpu')[0]
        pred=[]
        for box in result.boxes.cpu():
            xy=np.clip(box.xyxy[0].numpy().astype(float),0,[width,height]*2)
            if xy[2]>xy[0] and xy[3]>xy[1]:pred.append([int(box.cls.item()),float(box.conf.item()),*xy.tolist()])
        cv_records.append(dict(image=path.name,width=width,height=height,gt=gt,pred=pred))
    cv_classes,cv_macro=threshold_scan(cv_records,[cv_threshold])
    cv_classes.to_csv(cv_eval_dir/'per_class_fixed_threshold.csv',index=False)
    cv_summary=dict(model=CV_MODEL,fold=CV_FOLD,validation_images=len(cv_records),
                    **cv_ap,**cv_macro.iloc[0].to_dict(),weights_sha256=cv_sha(cv_best),
                    folds_sha256=cv_sha(cv_package/'fold_manifest.csv'),
                    labels_sha256=cv_sha(cv_package/'label_checksums.json'),
                    ultralytics=ultralytics.__version__,torch=torch.__version__)
    (cv_eval_dir/'summary.json').write_text(json.dumps(cv_summary,indent=2))
    (cv_eval_dir/'oof_predictions.json').write_text(json.dumps(cv_records))
    display(pd.DataFrame([cv_summary]));display(cv_classes)
finally:
    del cv_model;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
cv_export=cv_root/'exports'/f'{cv_slug}_fold_{CV_FOLD}'
cv_export.mkdir(parents=True,exist_ok=True)
for src,dst in [(cv_run,cv_export/'run'),(cv_eval_dir,cv_export/'evaluation'),
                (cv_root/f'fold_{CV_FOLD}',cv_export/'dataset')]:
    shutil.copytree(src,dst,dirs_exist_ok=True)
for name in ['fold_manifest.csv','label_checksums.json','fold_summary.csv',f'{cv_slug}_args.yaml']:
    shutil.copyfile(cv_package/name,cv_export/name)
cv_archive=shutil.make_archive(str(cv_root/f'{cv_slug}_fold_{CV_FOLD}_results'),'zip',root_dir=cv_export)
with ZipFile(cv_archive) as z:assert z.testzip() is None
print('Скачай архив и сохрани как новую версию Dataset с результатами:',cv_archive)
display(FileLink(cv_archive))
