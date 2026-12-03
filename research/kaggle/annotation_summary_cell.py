# Г. Сравнение после выполнения обоих вариантов.
ae_summaries = [ae_root / 'evaluations' / arm / 'summary.json' for arm in ['original', 'updated']]
assert all(p.is_file() for p in ae_summaries), 'Сначала оцени оба обучения ячейкой В.'
results = [json.loads(p.read_text()) for p in ae_summaries]
for key in ['manifest_sha256', 'pretrained_sha256', 'protocol_sha256', 'ultralytics', 'torch', 'validation_images']:
    assert results[0][key] == results[1][key], f'Несопоставимые запуски: {key}'
for key in ['ultralytics', 'torch', 'gpu', 'protocol_sha256']:
    assert results[0]['training_environment'][key] == results[1]['training_environment'][key], f'Разная среда обучения: {key}'
columns = ['map50', 'map50_95', 'plane_ap50', 'car_ap50', 'ship_ap50',
           'macro_f1', 'macro_f2', 'macro_precision', 'macro_recall', 'tp', 'fp', 'fn']
comparison = pd.DataFrame(results).set_index('arm')[columns]
comparison.loc['updated_minus_original'] = comparison.loc['updated'] - comparison.loc['original']
comparison.to_csv(ae_root / 'comparison.csv')
display(comparison)
print('Один парный эксперимент, seed=42. Это оценка эффекта при фиксированном протоколе, не доказательство для всех запусков.')
