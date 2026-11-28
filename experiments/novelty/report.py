"""Paired evaluation of the four strategies within the same fold and novelty bin."""
from pathlib import Path

import numpy as np
import pandas as pd
from .common import OUT, ACTIONS, LEVELS, PROTOCOLS, prepared, file_sha256, read, save, auc, lock

def fold_scores(block, protocol, fold):
    cells = []
    for level in ("all", *LEVELS):
        part = block if level == "all" else block[block.level == level]
        baseline = auc(part.label, part.Baseline)
        for action in ACTIONS:
            score = auc(part.label, part[action])
            cells.append(dict(protocol=protocol, fold=fold, level=level, action=action, rows=len(part),
                              entities=part.entity.nunique(), positive=int(part.label.sum()),
                              negative=int((part.label == 0).sum()), auc=score,
                              gain=None if score is None else score-baseline))
    return cells

def contrasts(cells):
    table = pd.DataFrame(cells).pivot(index=["protocol","fold","action"],columns="level",values="gain")
    table = table.loc[table.index.get_level_values("action")!="Baseline"].copy()
    table["far_minus_near"] = table["far"] - table["near"]
    # The interaction and both individual gains must use precisely the same folds.
    return table.reset_index()

def summarize():
    meta = prepared()
    reference = pd.read_csv(OUT/"rows.csv", float_precision="round_trip")
    root = OUT/"run"
    if (root/"identity.json").exists():
        identity = read(root/"identity.json")
        assert identity["prepared"] == file_sha256(OUT/"prepared.json")
        assert identity["run_code"] == file_sha256(Path(__file__).with_name("run.py"))
        assert identity["common_code"] == file_sha256(Path(__file__).with_name("common.py"))
    cells, completed = [], []
    for protocol in PROTOCOLS:
        for fold in range(5):
            path = root/protocol/f"fold{fold}"
            if not (path/"complete.json").exists():
                continue
            done = read(path/"complete.json")
            assert not done["smoke"] and done["protocol"]==protocol and done["fold"]==fold
            assert all(file_sha256(path/k)==v for k,v in done["files"].items())
            pred = pd.read_csv(path/"predictions.csv",float_precision="round_trip")
            block = reference[(reference.protocol==protocol)&(reference.fold==fold)].copy()
            assert pred.row_id.tolist()==block.row_id.tolist()
            assert np.array_equal(pred.Baseline,block.baseline) and np.isfinite(pred[list(ACTIONS)]).all().all()
            for action in ACTIONS:
                block[action]=pred[action].to_numpy()
            cells.extend(fold_scores(block, protocol, fold))
            completed.append([protocol,fold])
    baseline = pd.DataFrame(read(OUT/"baseline_cells.json"))
    lines=["# Аугментация и новизна на опубликованных фолдах AptaBench","",
           f"Полных блоков с четырьмя стратегиями: {len(completed)}/10. Один блок — один протокол и фолд. "
           ("Итоговое сравнение включает все десять блоков." if len(completed)==10
            else "Серия неполная: таблицы включают только завершённые блоки."),"",
           "Исходные 6289 наблюдений. Пять опубликованных фолдов каждого протокола. LightGBM, seed модели 42. "
           "Границы — тертили сходства уникальных отложенных объектов по всем фолдам своего протокола. "
           "Определены только по признакам, до оценки эффектов. При равенстве нижней границе объект попадает "
           "в среднюю группу, при равенстве верхней — в близкую. Для каждого объекта сравнение ведётся только "
           "с реальными обучающими объектами его фолда.","",
           "| Протокол | Нижняя граница | Верхняя граница |",
           "|---|---:|---:|"]
    for protocol,(lo,hi) in meta["cutoffs"].items():
        lines.append(f"| {protocol} | {lo:.6f} | {hi:.6f} |")
    lines+=["","apt — направленный SequenceMatcher(test, train) исходных строк. "
             "mol — Tanimoto по битовым отпечаткам Morgan радиуса 2, 1024 бита.","",
             "| Протокол | Группа | Объекты | Строки | + | − | Фолды с AUC | Средний baseline AUC |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (protocol,level),part in baseline.groupby(["protocol","level"],sort=False):
        lines.append(f"| {protocol} | {level} | {part.entities.sum()} | {part.rows.sum()} | "
                     f"{part.positive.sum()} | {part.negative.sum()} | {part.auc.count()}/5 | {part.auc.mean():.4f} |")
    lines+=["","ROC-AUC рассчитывается по реальным строкам взаимодействий внутри каждого фолда и уровня. "
             "Средние по фолдам невзвешенные. Одна молекула или последовательность может участвовать в нескольких "
             "взаимодействиях. Пустая или одноклассовая группа получает NA.","",
             "Прямое сравнение близких и далёких групп baseline на общих фолдах:",""]
    for protocol in PROTOCOLS:
        pivot=baseline[baseline.protocol==protocol].pivot(index="fold",columns="level",values="auc").dropna(subset=["far","near"])
        lines.append(f"- {protocol}, фолды {', '.join(map(str,pivot.index))}: "
                     f"far {pivot.far.mean():.4f}, middle {pivot.middle.mean():.4f}, near {pivot.near.mean():.4f}.")
    if cells:
        frame=pd.DataFrame(cells)
        frame.to_csv(OUT/"augmentation_by_fold_and_level.csv",index=False)
        paired=contrasts(cells)
        paired.to_csv(OUT/"far_minus_near_by_fold.csv",index=False)
        means=frame.groupby(["protocol","level","action"],sort=False).agg(
            available_folds=("auc","count"), mean_auc=("auc","mean"),mean_gain=("gain","mean")).reset_index()
        means.to_csv(OUT/"augmentation_by_level.csv",index=False)
        lines+=["",f"Сравнение четырёх стратегий по завершённым блокам ({len(completed)}/10).","",
                "| Протокол | Группа | Фолды | Baseline | SeqAug | MolAug | DualAug |",
                "|---|---|---:|---:|---:|---:|---:|"]
        for (protocol,level),part in means.groupby(["protocol","level"],sort=False):
            vals=part.set_index("action").loc[list(ACTIONS)]
            scores=[f"{x:.4f}" if pd.notna(x) else "NA" for x in vals.mean_auc]
            lines.append(f"| {protocol} | {level} | {int(vals.available_folds.iloc[0])} | "+" | ".join(scores)+" |")
        lines+=["","Для каждого фолда и уровня Δ = AUC стратегии − AUC baseline. "
                "Проверка большей пользы вдали использует Δ(far) − Δ(near). Положительный контраст "
                "и положительный Δ(far) отвечают на разные вопросы. Таблица использует одинаковые "
                "фолды по обе стороны сравнения.","",
                "| Протокол | Стратегия | Общих фолдов | Среднее Δ far | Среднее Δ near | Разница | Δ far > 0 | Разница > 0 |",
                "|---|---|---:|---:|---:|---:|---:|---:|"]
        for (protocol,action),part in paired.groupby(["protocol","action"],sort=False):
            eligible=part.dropna(subset=["far_minus_near"])
            if len(eligible):
                lines.append(f"| {protocol} | {action} | {len(eligible)} | {eligible.far.mean():+.4f} | "
                             f"{eligible.near.mean():+.4f} | {eligible.far_minus_near.mean():+.4f} | "
                             f"{int((eligible.far>0).sum())} | {int((eligible.far_minus_near>0).sum())} |")
        lines+=["","По каждому фолду сохранены исходные предсказания и обе компоненты контраста. "
                "Результаты описательные: один seed модели, перекрывающиеся обучающие выборки, "
                "различия в составе взаимодействий между группами."]
    else:
        lines+=["","Для оценки выигрыша аугментации нужны построчные предсказания SeqAug, MolAug и DualAug "
                "на этих же опубликованных фолдах. В этой версии отчёта доступны только baseline и состав групп."]
    save(OUT/"status.json",{"baselines":10,"completed_four_strategy_blocks":completed,
                            "all_published_folds_complete":len(completed)==10})
    (OUT/"Novelty_results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Report: {OUT/'Novelty_results.md'}; completed {len(completed)}/10",flush=True)

if __name__=="__main__":
    with lock():
        summarize()
