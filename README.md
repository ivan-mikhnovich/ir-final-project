# VK MARCO: переранжирование поисковой выдачи

Иван Михнович · Kaggle: [ivanmikhnovich](https://www.kaggle.com/ivanmikhnovich) · [Условие проекта](https://github.com/RuslanAllayarov/ir-course-hse-2026/tree/main/project) · [Ноутбук защиты](notebook/defense.ipynb) · [Слайды (PDF)](presentation/slides.pdf) · [Отчёт](REPORT.md)

Для каждого запроса уже известны документы-кандидаты. `solution.py` записывает числовой балл для каждого кандидата. Kaggle сортирует документы внутри запроса и оценивает первую десятку.

**[Итог Kaggle](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/leaderboard) — 12-е место из 34 команд.** На закрытой части Qwen с LoRA получил **0.65972** по nDCG@10 против **0.59422** у BM25F преподавателя. Чтобы воспроизвести лучший результат, запустите `make predict-qwen` на GPU. **Для быстрой проверки на CPU** рекомендую CatBoost: **0.63610** за две минуты 12 секунд на всём тесте.

*Magnum Opus* — моё шутливое название лексического решения, сокращённо **Magnum**. Среди моих посылок во втором ДЗ оно заняло самое высокое место в публичной таблице. После открытия закрытой части того задания решение заметно опустилось в рейтинге. В финальный проект я перенёс метод, но не оценки из ДЗ. На закрытой части проекта смесь получила **0.59750**.

## Получить CSV

Нужны Linux, Python 3.12, `uv` и `make`. Примите [приглашение в соревнование](https://www.kaggle.com/t/cc1cd78712d742e6873be32536efa54e). Из корня репозитория распакуйте в `data/` файлы [со страницы данных Kaggle](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data):

```bash
mkdir -p data
unzip -n ~/Downloads/search-project-vk-ir-hse-fall-2026.zip -d data
make predict-boost
```

Файл `data/submission-boost.csv` содержит `ObjectId,Score` в порядке `objects.csv`. Программа не отправляет его на Kaggle. Для предсказания нужны `vkmarco-docs.tsv`, `vkmarco-doceval-queries.tsv` и `objects.csv`; обучающие оценки не нужны.

| Метод             | Опубликованные веса                                       | Подготовить CSV       | Обучить новые веса                                       |
|-------------------|-----------------------------------------------------------|-----------------------|----------------------------------------------------------|
| Лексическая смесь | [lexical-model.json](lexical-model.json)                  | `make predict-magnum` | `make train-magnum MAGNUM_MODEL=data/models/magnum.json` |
| Qwen + LoRA       | [Адаптер шага 1000](models/qwen3-reranker-0.6b-step1000/) | `make predict-qwen`   | `make train-qwen`                                        |
| CatBoost          | [Деревья и таблицы признаков](models/boost/)              | `make predict-boost`  | `make train-boost`                                       |

Обучение дополнительно читает `vkmarco-doctrain-queries.tsv` и `vkmarco-doctrain-qrels.tsv`. Например, `make predict-boost BOOST_MODEL=data/models/boost-trained` использует заново обученную модель вместо опубликованной. Цели `make` вызывают [`solution.py`](solution.py) через `uv`; версии закреплены в `uv.lock`, для `pip` есть [requirements.txt](requirements.txt).

## Время и память

- **CPU, Ryzen 9 5950X, восемь рабочих процессов.** Лексика: около 147 с до записи модели (по меткам времени файлов), 119.62 с на полный тест. Пик суммарной памяти процессов с учётом общих страниц (PSS) при предсказании — 1.04 ГиБ. CatBoost: 309.62 с в исходном эксперименте с обучением и проверкой, 131.97 с на тест. `make train-boost` только обучает модель. При предсказании GNU `time` показал 641 736 КиБ maxRSS; это не суммарная память всех процессов. Для этих методов GPU и PyTorch не нужны.
- **Qwen, RTX 3090 с 24 ГиБ видеопамяти.** Цикл обучения до шага 1000 занял пять часов 46 минут. Расчёт тестового CSV с готовыми токенами — три с половиной часа. При первом запуске нужны совместимый с CUDA 12.8 драйвер и время на токенизацию. Программа сама скачивает [базовые веса Qwen](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473). Оба кэша токенов вместе занимают менее четырёх ГБ сверх корпуса (16.8 ГБ), весов и окружения.

**После прерывания Qwen** повторите ту же команду с теми же входами, путями и GPU. `make train-qwen` продолжит с последнего сохранённого шага в `training.pt`. Программа сохраняет состояние каждые десять шагов. `make predict-qwen` пропустит уже записанные в SQLite пакеты прогнозов. Незавершённую токенизацию программа начнёт заново.

В [results.json](results.json) приведены номера посылок, границы замеров и SHA-256 исходных CSV. Сравните их с выводом `sha256sum data/submission-*.csv`. Для Qwen побайтное совпадение зависит от GPU и округления в BF16.

## Материалы защиты

[Ноутбук](notebook/defense.ipynb) уже выполнен. Для просмотра не нужны данные или GPU. Для повторного запуска распакуйте данные в `data/` и выполните из корня проекта:

```bash
uv run --isolated --locked --group boost --with jupytext --with ipykernel --with nbconvert \
  jupytext --to ipynb --execute notebook/defense.py
```

Команда заново обучает оба CPU-метода и создаёт их CSV в новом каталоге `data/defense-*`. Qwen не запускается. Для него ноутбук сопоставляет [сохранённые прогнозы](notebook/qwen-validation.csv) с обучающей разметкой по `QueryId` и `DocumentId`. Столбцы `base` и `lora` содержат баллы до и после дообучения. Это 8 180 кандидатов для 256 проверочных запросов, не тест Kaggle.

**Пересобрать слайды и график:** `uv run --script presentation/build.py`. Для сборки нужны `fontconfig` и DejaVu Sans; для просмотра готового PDF они не нужны. TeX не используется.
