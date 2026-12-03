# 2.8 Г. Собрать доступные результаты; обучений эта ячейка не запускает.
cv_summaries={}
cv_paths=list((cv_root/'evaluations').glob('*/summary.json'))+list(Path('/kaggle/input').rglob('summary.json'))
for path in cv_paths:
    row=json.loads(path.read_text())
    if not all(k in row for k in ['model','fold','folds_sha256','labels_sha256','map50','macro_f1']):continue
    if row['folds_sha256']!=cv_sha(cv_package/'fold_manifest.csv'):continue
    assert row['labels_sha256']==cv_sha(cv_package/'label_checksums.json'),path
    key=(row['model'],row['fold'])
    if key in cv_summaries:
        assert row==cv_summaries[key],f'Два разных результата одного фолда: {key}'
    cv_summaries[key]=row
assert cv_summaries,'Пока нет завершённых оценок'
cv_table=pd.DataFrame(cv_summaries.values()).sort_values(['model','fold'])
display(cv_table)
cv_table.to_csv(cv_root/'completed_folds.csv',index=False)
cv_metric_names=['map50','map50_95','plane_ap50','car_ap50','ship_ap50','macro_f1','macro_f2']
for name,frame in cv_table.groupby('model'):
    if len(frame)!=3:
        print(name,': готово',len(frame),'из 3; итоговые mean/std пока не считаем')
        continue
    cv_stats=frame[cv_metric_names].agg(['mean','std'])
    display(cv_stats)
    cv_stats.to_csv(cv_root/(name.lower().replace('-','_')+'_mean_std.csv'))
    print('std — выборочное стандартное отклонение (ddof=1), не доверительный интервал.')
print('OOF-предсказания сохранены по фолдам. OOF-ансамбль не строился.')
