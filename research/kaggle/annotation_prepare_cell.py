# А. Подготовка двух вариантов данных. Можно запускать повторно после перезапуска.
packages = list(Path('/kaggle/input').rglob('annotation_experiment_manifest.csv'))
assert len(packages) == 1, f'Нужен один подключённый пакет эксперимента, найдено: {len(packages)}'
ae_package = packages[0].parent
ae_protocol = json.loads((ae_package / 'protocol.json').read_text())
ae_manifest = pd.read_csv(packages[0])
ae_root = Path('/kaggle/working/annotation_ablation_v1')
ae_root.mkdir(parents=True, exist_ok=True)
def ae_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert ae_sha(packages[0]) == ae_protocol['manifest_sha256']
ae_pretrained = ae_package / 'pretrained/yolo11s.pt'
assert ae_sha(ae_pretrained) == ae_protocol['pretrained_sha256']
assert ae_manifest.image.is_unique
assert ae_manifest.groupby('partition_group').split.nunique().max() == 1
ae_sources = {}
ae_names = set(ae_manifest.image)
for path in Path('/kaggle/input').rglob('*.jpg'):
    if path.name in ae_names:
        ae_sources.setdefault(path.name, []).append(path)
assert set(ae_sources) == ae_names, 'Не все фотографии найдены: подключи данные соревнования.'
def ae_copy(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and ae_sha(target) == expected:
        return
    assert ae_sha(source) == expected, f'Не совпадает отпечаток: {source}'
    if target.exists() or target.is_symlink():
        raise RuntimeError(f'Конфликт файла: {target}. Сохрани его отдельно перед заменой.')
    shutil.copyfile(source, target)
for row in tqdm(list(ae_manifest.itertuples()), desc='Подготовка одинаковых изображений'):
    source = next((p for p in ae_sources[row.image] if ae_sha(p) == row.image_sha256), None)
    assert source is not None, f'Исходное изображение изменилось: {row.image}'
    for arm in ['original', 'updated']:
        base = ae_root / 'datasets' / arm
        ae_copy(source, base / 'images' / row.image, row.image_sha256)
        version = arm if row.split == 'train' else 'updated'
        label = Path(row.image).with_suffix('.txt').name
        ae_copy(ae_package / f'{version}_labels' / label,
                base / 'labels' / label, getattr(row, version + '_sha256'))
for arm in ['original', 'updated']:
    base = ae_root / 'datasets' / arm
    for split in ['train', 'val']:
        paths = [str(base / 'images' / name) for name in ae_manifest.loc[ae_manifest.split == split, 'image']]
        (base / f'{split}.txt').write_text('\n'.join(paths) + '\n')
    data = dict(path=str(base), train=str(base / 'train.txt'), val=str(base / 'val.txt'),
                names={0: 'plane', 1: 'car', 2: 'ship'})
    (base / 'data.yaml').write_text(json.dumps(data))
print(ae_manifest.groupby('split').size().to_string())
print('Общая validation: обновлённая разметка, 715 изображений.')
print('Готово:', ae_root)
