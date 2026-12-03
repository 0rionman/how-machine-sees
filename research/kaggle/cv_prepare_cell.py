# 2.8 А. Выполнить после общей ячейки импортов.
cv_matches=list(Path('/kaggle/input').rglob('fold_manifest.csv'))
assert len(cv_matches)==1, f'Подключи один Dataset group-cv-v1: {cv_matches}'
cv_package=cv_matches[0].parent
cv_frame=pd.read_csv(cv_matches[0])
assert len(cv_frame)==3591 and cv_frame.image.is_unique
assert set(cv_frame.fold)=={0,1,2}
assert cv_frame.groupby('partition_group').fold.nunique().max()==1
cv_sources=[p for p in Path('/kaggle/input').rglob('images')
            if p.parent.name=='train' and (p/cv_frame.image.iloc[0]).is_file()]
assert len(cv_sources)==1,cv_sources
cv_source=cv_sources[0]
cv_root=Path('/kaggle/working/group_cv_v1');cv_root.mkdir(exist_ok=True)
cv_checks={r['image']:r for r in json.loads((cv_package/'label_checksums.json').read_text())}
def cv_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def cv_copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_symlink() or (dst.exists() and cv_sha(src)!=cv_sha(dst)):
        raise RuntimeError(f'Другой файл уже существует: {dst}. Используй новую рабочую папку.')
    if not dst.exists():shutil.copyfile(src,dst)
for row in tqdm(list(cv_frame.itertuples()),desc='Подготовка CV'):
    name=Path(row.image).stem+'.txt'
    src=cv_source/row.image
    assert src.is_file(),src
    with Image.open(src) as im:im.verify()
    original=cv_package/'original_labels'/name
    assert cv_sha(original)==cv_checks[row.image]['original_sha256']
    cv_copy(src,cv_root/'original/images'/row.image)
    cv_copy(original,cv_root/'original/labels'/name)
    if row.has_denis:
        ref=cv_package/'denis_labels'/name
        assert cv_sha(ref)==cv_checks[row.image]['denis_sha256']
        cv_copy(src,cv_root/'denis/images'/row.image)
        cv_copy(ref,cv_root/'denis/labels'/name)
for cv_fold in range(3):
    train=cv_frame[cv_frame.fold!=cv_fold]
    val=cv_frame[cv_frame.fold==cv_fold]
    assert set(train.partition_group).isdisjoint(val.partition_group)
    folder=cv_root/f'fold_{cv_fold}';folder.mkdir(exist_ok=True)
    for filename,frame,version in [('train.txt',train,'original'),('val_original.txt',val,'original'),
                                   ('val_denis.txt',val[val.has_denis],'denis')]:
        (folder/filename).write_text('\n'.join(str(cv_root/version/'images'/name) for name in frame.image)+'\n')
    for version in ['original','denis']:
        (folder/f'{version}.yaml').write_text(yaml.safe_dump(dict(path=str(folder),train='train.txt',
                    val=f'val_{version}.txt',names={0:'plane',1:'car',2:'ship'})))
    # val_original служит для best.pt/early stopping; Denis — фиксированная оценка.
cv_frame.to_csv(cv_root/'fold_manifest.csv',index=False)
display(pd.read_csv(cv_package/'fold_summary.csv'))
print('Готово. Следующий шаг: ячейка Б, модель YOLO11s, фолд 0.')
