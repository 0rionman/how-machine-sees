# Функции раздела 2.6. Импорты находятся в общей ячейке ноутбука.
def threshold_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def threshold_iou(box, boxes):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    lo = np.maximum(box[:2], boxes[:, :2])
    hi = np.minimum(box[2:], boxes[:, 2:])
    overlap = np.maximum(hi - lo, 0).prod(axis=1)
    union = np.maximum(box[2:] - box[:2], 0).prod() + np.maximum(
        boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1) - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def threshold_match(record, confidence, iou_cutoff=0.5):
    # Сначала более уверенные рамки; один GT может быть зачтён только один раз.
    # Это явно заданная диагностика TP/FP/FN, не замена evaluator для mAP.
    gt = record['gt']
    used = set()
    matches = []
    for idx in sorted(range(len(record['pred'])),
                      key=lambda i: (-record['pred'][i][1], i)):
        pred = record['pred'][idx]
        if pred[1] < confidence:
            continue
        candidates = [j for j, g in enumerate(gt) if j not in used and g[0] == pred[0]]
        match = None
        if candidates:
            overlaps = threshold_iou(np.asarray(pred[2:]), [gt[j][1:] for j in candidates])
            best = int(np.argmax(overlaps))
            if overlaps[best] >= iou_cutoff:
                match = candidates[best]
                used.add(match)
        matches.append((idx, match))
    return matches, [j for j in range(len(gt)) if j not in used]


def threshold_scan(records, thresholds):
    support = np.zeros(3, dtype=int)
    scores = [[] for _ in range(3)]
    true_scores = [[] for _ in range(3)]
    # Matching выполняется один раз. Удаление рамок с меньшим confidence
    # не меняет результаты более уверенных рамок при таком порядке matching.
    for record in records:
        for g in record['gt']:
            support[int(g[0])] += 1
        matches, _ = threshold_match(record, 0.0)
        for index, matched in matches:
            pred = record['pred'][index]
            cls = int(pred[0])
            scores[cls].append(pred[1])
            if matched is not None:
                true_scores[cls].append(pred[1])
    assert (support > 0).all(), 'Для macro нужны объекты всех трёх классов'
    sorted_scores = [np.sort(x) for x in scores]
    sorted_true = [np.sort(x) for x in true_scores]
    rows = []
    for threshold in thresholds:
        for cls, name in enumerate(['plane', 'car', 'ship']):
            count = len(scores[cls]) - np.searchsorted(sorted_scores[cls], threshold, side='left')
            tp = len(true_scores[cls]) - np.searchsorted(sorted_true[cls], threshold, side='left')
            fp, fn = count - tp, support[cls] - tp
            precision = tp / count if count else 0.0
            recall = tp / support[cls]
            rows.append(dict(threshold=float(threshold), class_id=cls, class_name=name,
                             support=int(support[cls]), tp=int(tp), fp=int(fp), fn=int(fn),
                             precision=float(precision), recall=float(recall),
                             f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.0,
                             f2=float(5*tp/(5*tp+fp+4*fn)) if 5*tp+fp+4*fn else 0.0))
    classes = pd.DataFrame(rows)
    macro = classes.groupby('threshold', as_index=False).agg(
        macro_f1=('f1', 'mean'), macro_f2=('f2', 'mean'),
        macro_precision=('precision', 'mean'), macro_recall=('recall', 'mean'),
        tp=('tp', 'sum'), fp=('fp', 'sum'), fn=('fn', 'sum'))
    return classes, macro


def threshold_choose(macro, metric):
    # Точный максимум сетки; при равенстве до 1e-12 выбираем меньший порог.
    best = macro[metric].max()
    return float(macro.loc[np.isclose(macro[metric], best, rtol=0, atol=1e-12),
                           'threshold'].min())


def threshold_load_gt(path, width, height):
    boxes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        values = np.asarray(list(map(float, line.split())))
        assert len(values) == 5 and np.isfinite(values).all(), path
        cls, cx, cy, bw, bh = values
        assert cls in (0, 1, 2) and bw > 0 and bh > 0, path
        box = np.asarray([(cx-bw/2)*width, (cy-bh/2)*height,
                          (cx+bw/2)*width, (cy+bh/2)*height])
        box = np.clip(box, 0, [width, height, width, height])
        assert box[2] > box[0] and box[3] > box[1], path
        boxes.append([int(cls), *box.tolist()])
    return boxes
