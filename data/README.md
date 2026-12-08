# Данные: Heart Disease UCI (Cleveland)

Файл `heart_disease_cleveland.csv` — выгрузка датасета **Heart Disease**
(UCI Machine Learning Repository, id 45), подвыборка Cleveland.

| Поле | Значение |
|---|---|
| Строк | 303 |
| Колонок | 14 (13 признаков + цель `num`) |
| Пропуски | `ca` — 4, `thal` — 2 (оставлены как NaN) |
| Цель | `num` = 0 (здоров) … 4 (степень ССЗ); в проекте бинаризуется в `num > 0` |
| Классы | 164 здоровых / 139 с ССЗ |
| SHA-256 | `c3855e7c0a818f03a1e90e4f23e0ad5d058dfbd1f276f1aab15d1f02693c1d0d` |
| Размер | 16 КБ |

## Признаки

| Колонка | Смысл | Тип / коды |
|---|---|---|
| `age` | возраст, лет | число |
| `sex` | пол | 0 — женщина, 1 — мужчина |
| `cp` | тип боли в груди | 1 — типичная стенокардия, 2 — атипичная, 3 — неангинозная, 4 — бессимптомно |
| `trestbps` | АД покоя, мм рт. ст. | число |
| `chol` | холестерин, мг/дл | число |
| `fbs` | сахар натощак > 120 мг/дл | 0/1 |
| `restecg` | ЭКГ покоя | 0 — норма, 1 — нарушение ST–T, 2 — гипертрофия ЛЖ |
| `thalach` | максимальная ЧСС | число |
| `exang` | стенокардия при нагрузке | 0/1 |
| `oldpeak` | депрессия ST при нагрузке, мм | число |
| `slope` | наклон ST | 1 — восходящий, 2 — плоский, 3 — нисходящий |
| `ca` | число поражённых сосудов | 0–3, есть NaN |
| `thal` | дефект перфузии | 3 — норма, 6 — фиксированный дефект, 7 — обратимый дефект, есть NaN |
| `num` | целевая переменная | 0–4 |

## Источник и цитирование

UCI Machine Learning Repository. Heart Disease. Dataset ID 45.
<https://archive.ics.uci.edu/dataset/45/heart+disease>

Detrano R., Janosi A., Steinbrunn W., Pfisterer M., Schmid J.-J.,
Sandhu S., Guppy K. H., Lee S., Froelicher V. International application of a
new probability algorithm for the diagnosis of coronary artery disease.
*American Journal of Cardiology*, 64(5):304–310, 1989.

Датасет распространяется UCI для исследовательских целей; при использовании
ссылайтесь на источник выше. Код проекта не перелицензирует данные.

## Как пересоздать файл

```bash
pip install -r requirements-dev.txt
python scripts/download_data.py
```

Скрипт скачивает датасет через `ucimlrepo` и сохраняет те же 14 колонок.
Пайплайн проекта в сети не нуждается: используется закоммиченный CSV.
