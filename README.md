# XAI: объяснение риска сердечно-сосудистых заболеваний

Проект по дизайн-документу HW 3 (задача T3, UCI Heart Disease Cleveland):
CatBoost + TreeSHAP, проверка объяснений и готовые ответы двум пользователям —
врачу и комиссии по внедрению.

**Стек:** Python 3.12, CatBoost 1.2.10, SHAP 0.54.1, scikit-learn 1.9.1.
Всё считается на CPU за ~35 секунд, без сети и GPU.

---

## Что сдаётся: три части проекта

| Требование | Где лежит | Статус |
|---|---|---|
| **Код** — воспроизводимая реализация дизайн-дока | [`src/`](src/), [`notebooks/Heart_Disease_UCI.ipynb`](notebooks/Heart_Disease_UCI.ipynb) | ✅ один запуск `python -m src.run_all` пересобирает все метрики и графики |
| **Проверка объяснения** | [`src/checks.py`](src/checks.py), [`results/metrics.json`](results/metrics.json), §5 [дизайн-дока](docs/design_doc.md) | ✅ аддитивность, deletion, bootstrap-стабильность, согласие с permutation importance |
| **Ответы пользователям объяснения** | [`docs/user_answers.md`](docs/user_answers.md), `python -m src.explain` | ✅ врач и комиссия: 12 вопросов с ответами на реальных числах |
| **Дизайн-док** | [`docs/design_doc.md`](docs/design_doc.md) | ✅ версия 3: что реализовано, результаты, ограничения |
| **План защиты 10 минут** | [`docs/defense.md`](docs/defense.md) | ✅ тайминг, демо, вероятные вопросы |

---

## Главные результаты

Модель: `CatBoostClassifier` (300 деревьев, lr 0.05, depth 4, seed 42),
бинарная цель «есть ССЗ», split 242/61 со стратификацией.

| Метрика | Значение |
|---|---:|
| ROC-AUC | **0.9535** |
| Accuracy | 0.8525 |
| Precision | 0.7714 |
| Recall | 0.9643 |
| F1 | 0.8571 |
| LogLoss | 0.3137 |
| Brier | 0.0933 |
| TN / FP / FN / TP | 25 / 8 / 1 / 27 |

Для сравнения обучена логистическая регрессия (медианная импутация + стандартизация): **AUC 0.9513**, accuracy 0.8689. Разница по AUC — 0.0022, то есть на 61 объекте качество сопоставимо; именно поэтому вопрос комиссии «какой модели верить» решается проверками объяснений, а не только AUC.

Проверка объяснения:

| Проверка | Результат | Порог | Что означает |
|---|---:|---:|---|
| Аддитивность SHAP | max error **5.3e-15** | < 1e-5 | разложение математически корректно |
| Faithfulness (deletion) | **1.82x** к случайному | > 1x | удаление «важных» признаков сильнее меняет прогноз |
| Стабильность (bootstrap Spearman) | **0.984 ± 0.010** | > 0.7 | рейтинг признаков воспроизводится |
| Согласие с permutation importance | **Spearman 0.764**, топ-5 — 4/5 | > 0.5 | SHAP не противоречит независимому методу |

Глобальные драйверы: `ca` (1.10), `thal` (0.95), `cp` (0.69), `oldpeak` (0.46),
`sex` (0.44). Сахар натощак `fbs` модель почти не использует (0.017) — это
хороший признак того, что она не хватается за слабый фактор.

### Локальное объяснение: высокий риск

Пациент 51 (риск **99.6%**): `thal = обратимый дефект` (+1.26),
`ca = 1 сосуд` (+1.10), `oldpeak = 2.8 мм` (+0.85), `cp = бессимптомно` (+0.77),
`age = 60 лет` (+0.43). Все крупные вклады положительные — модель уверена.

![Waterfall: пациент с высоким риском](figures/fig2a_patient_high.png)

### Локальное объяснение: пограничный случай

Пациент №1 из дизайн-дока (риск **49.6%**): возраст (+1.08), тип боли (+0.71)
и холестерин (+0.46) повышают риск, но нормальная перфузия (`thal = норма`,
−0.80), чистые сосуды (`ca = 0`, −0.76) и хороший стресс-тест (`thalach = 182`,
−0.35) компенсируют вклад. Это ответ на вопрос «почему риск не высокий,
хотя холестерин 271».

![Waterfall: пациент №1](figures/fig2b_patient_pilot.png)

---

## Быстрый старт

Нужен Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.run_all              # ~35 c: модель, SHAP, проверки, графики
```

Что появится:

```
models/catboost_heart.cbm     обученная модель (в git не входит)
results/metrics.json          все числа: AUC, проверки, вклады пациентов
figures/fig*.png             6 графиков для отчёта и защиты
```

### Ответы пользователям из командной строки

```bash
# врач: почему у пациента высокий риск (пациент с максимальным риском)
python -m src.explain --patient high

# врач: пациент №1 из дизайн-дока, пограничный случай
python -m src.explain --patient 0

# комиссия: какой модели верить при равном AUC
python -m src.explain --committee
```

`--committee` читает готовый `results/metrics.json` (он лежит в репозитории),
поэтому команда работает сразу после клонирования. Если вы пересчитали
пайплайн, файл обновится.

### Ноутбук

В GitHub ноутбук уже содержит сохранённые выводы. Перезапустить его в том же
окружении можно так:

```bash
pip install -r requirements-dev.txt
python -m ipykernel install --user --name xai-heart --display-name "XAI Heart"
python -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=xai-heart notebooks/Heart_Disease_UCI.ipynb
```

---

## Структура репозитория

```
.
├── data/
│   ├── heart_disease_cleveland.csv   # 303×14, зафиксированные данные
│   └── README.md                     # источник, лицензия, пропуски
├── docs/
│   ├── design_doc.md                 # дизайн-док v3 (главный документ)
│   ├── user_answers.md               # ответы врачу и комиссии
│   └── defense.md                    # план защиты на 10 минут
├── figures/                          # графики, пересобираются run_all
├── notebooks/
│   └── Heart_Disease_UCI.ipynb       # ноутбук с выполнениями
├── results/
│   └── metrics.json                  # машинночитаемые результаты
├── scripts/
│   └── download_data.py              # как заново скачать исходный UCI CSV
├── src/
│   ├── config.py                     # пути, seed, параметры, словари признаков
│   ├── data.py                       # загрузка и фиксированный split
│   ├── model.py                      # обучение, метрики, save/load
│   ├── explain.py                    # SHAP, тексты для врача и комиссии, CLI
│   ├── checks.py                     # 4 проверки объяснений
│   ├── report.py                     # графики
│   └── run_all.py                    # весь пайплайн одной командой
├── requirements.txt                  # точные версии
└── README.md
```

---

## Воспроизводимость

- **Данные в репозитории** — пайплайн не ходит в интернет. Исходник UCI
  (id 45) сохранён в `data/heart_disease_cleveland.csv`; скрипт
  `scripts/download_data.py` показывает, как он получен.
- **Один seed** (`42`) для split, CatBoost, bootstrap и случайного baseline
  в deletion. CatBoost зафиксирован на `thread_count=1`.
- **Точные версии** зафиксированы в `requirements.txt`; фактические версии
  прогона записаны в `results/metrics.json` → `environment`.
- **Один вход** — `python -m src.run_all`; повторный запуск перезаписывает
  `results/metrics.json` и `figures/` теми же значениями.
- **Ноутбук** `notebooks/Heart_Disease_UCI.ipynb` содержит сохранённые выводы
  и запускается сверху вниз в том же окружении.

Проверено на Python 3.12.15 / Linux (WSL2), CPU only.

---

## Ограничения

1. **Малая выборка.** 303 пациента, один split 80/20. Bootstrap показывает
   устойчивость рейтинга внутри теста, но не заменяет внешнюю валидацию.
2. **Нет калибровки.** Вероятности CatBoost не откалиброваны; для клиники
   нужен calibration curve и решение о пороге.
3. **Коррелированные признаки.** `ca` и `thal` связаны; SHAP может делить
   вклад между ними. Согласие с permutation importance 0.764, а не 1.0:
   `sex` и `age` меняются местами в топ-5.
4. **SHAP — не причинность.** Объяснение отвечает «почему модель так решила»,
   а не «на сколько снизится риск при вмешательстве». Для второго нужны
   counterfactual / causal-анализ.
5. **Коды UCI.** `cp`, `thal`, `ca`, `slope` — категориальные, но модель
   видит их как числа. Для врача коды расшифровываются в тексте, но
   монотонных ограничений в модели нет.

---

## Данные и цитирование

UCI Machine Learning Repository, Heart Disease (Cleveland), id 45:
<https://archive.ics.uci.edu/dataset/45/heart+disease>.

Detrano R. et al. International application of a new probability algorithm
for the diagnosis of coronary artery disease. *Am J Cardiol*, 1989.

---

Автор: Танташев Руслан Рафаильевич · 2026 · проект к защите по курсу XAI.
