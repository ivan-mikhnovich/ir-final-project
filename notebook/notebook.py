# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: VK MARCO (Python 3.12)
#     language: python
#     name: vk-marco
# ---

# %% [markdown]
# # VK MARCO · Как поставить полезный ответ выше?
# **Иван Михнович** · ВШЭ · Информационный поиск и ранжирование
#
# Поисковик уже нашёл страницы. Моя задача — изменить их порядок **внутри каждого запроса**.
# Сравню три решения по качеству первой десятки и времени подготовки файла для Kaggle.

# %% jupyter={"source_hidden": true}
import json
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import pandas as pd

import figures as fig

root = Path.cwd().parent
sys.path.insert(0, str(root))
import data_io

data = root / 'data'
results = json.loads((root / 'results.json').read_text())
queries, ptr, cut, qids, docs, grades = data_io.train_rows(data)
test, objects, _, _ = data_io.read_test(data)
fig.task(cut, len(queries) - cut, len(test), len(objects))

# %% [markdown]
# ## 01 · Сколько стоит ошибка на первом месте?
# У документа есть **оценка эксперта** от $0$ до $3$, а модель выдаёт произвольный **балл**.
# Метрика переводит оценку $g$ в полезность $2^g-1$: оценкам $0, 1, 2, 3$ соответствуют $0, 1, 3, 7$.
# Kaggle сортирует по баллу. Чем выше документ, тем больше его полезность влияет на результат.
#
# Метрика nDCG@10 — отношение суммы вкладов в первой десятке к идеальной сумме.
# Итог усредняю по запросам.
#
# Размеченные запросы разделил на **Train** (11 634) и **Validation** (2 909).
# Все документы одного запроса остались вместе. **Test** — отдельные 2 000 запросов Kaggle без доступных нам оценок.

# %%
def ndcg10(grades, scores):
    gains = np.exp2(np.asarray(grades, dtype=float)) - 1
    order = np.argsort(-np.asarray(scores), kind='stable')[:10]
    discount = 1 / np.log2(np.arange(2, len(order) + 2))
    ideal = np.sort(gains)[::-1][:10] @ discount
    return (gains[order] @ discount) / ideal if ideal else 0.0


# Учебный пример: обмен, возврат, расписание. Меняем только порядок первых двух страниц.
rel = [2, 3, 0]
print(f'Сначала обмен: {ndcg10(rel, [8, 5, 1]):.3f}    →    '
      f'Сначала возврат: {ndcg10(rel, [5, 8, 1]):.3f}')

# %% [markdown]
# ## 02 · Слова и основы слов
# **Magnum Opus** — так я в шутку назвал своё лучшее решение в публичной таблице ДЗ №2.
# На закрытой части той домашки оно заметно опустилось. В проект я перенёс метод, а не разметку.
#
# BM25F учитывает редкость слов и различает заголовок и основной текст. Одну оценку получаю по словам с исправлением опечаток,
# вторую — по основам. Вес выбираю по nDCG на Train.
# Ниже запускаю `solution.py` на всём корпусе. Для сравнения беру сохранённые результаты на Validation.

# %%
run = Path(mkdtemp(prefix='defense-', dir=data))


def solution(method, model, *mode):
    cmd = [sys.executable, root / 'solution.py', '--method', method,
           '--model_file', model, *mode, '--workers', '8', data]
    start = perf_counter()
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
    return perf_counter() - start


lexical = run / 'magnum.json'
lex_train = solution('magnum', lexical, '--train')
lex_test = solution('magnum', lexical, '--submission_file', run / 'magnum.csv')
weight = json.loads(lexical.read_text())['tuned_stem_weight']
outer = results['validation']['outer']
fig.lexical(weight, outer)

# %% [markdown]
# **Что не сработало:** подбор веса дал всего +0,00024 к смеси поровну.
# Парный 95%-й интервал разницы включает ноль: от −0,00158 до +0,00206.
# А что, если ответ содержит «правила возврата» вместо «как вернуть»?
#
# ## 03 · Qwen учится сравнивать два ответа
# **Балл документа.** Qwen3-Reranker-0.6B читает запрос и один документ. Смотрю, насколько модель предпочитает ответ `yes` ответу `no`.
# Вычитаю логит `no` из логита `yes`. Разность вероятностей после softmax только по этим двум ответам даст тот же порядок документов.
#
# **Почему одна пара на запрос?** Для 9 307 запросов есть 2 295 586 пар документов с разными оценками эксперта.
# Чтобы сократить время обучения LoRA, для каждого запроса случайно выбрал одну такую пару.
# Так за 8 000 пар модель увидела 8 000 разных запросов.
#
# **Ошибка на паре.** На графике Δ — балл более релевантного документа минус балл менее релевантного.
# При Δ < 0 порядок неверный.
#
# **Вес пары** пропорционален разнице полезностей. На графике показан штраф без веса.
# При одинаковой Δ штраф для пары $(3, 0)$ в 7 раз больше, чем для $(1, 0)$.

# %%
model = root / 'models/qwen3-reranker-0.6b-step1000'
checkpoint = json.loads((model / 'checkpoint.json').read_text())
adapter = json.loads((model / 'adapter_config.json').read_text())
margin = np.linspace(-4, 4, 161)  # Балл лучшего документа минус балл худшего.
loss = np.logaddexp(0, -margin)
fig.pairwise(margin, loss, checkpoint, adapter['r'])

# %% [markdown]
# **Шаг AdamW:** 8 запросов по 2 документа → 16 баллов → 8 взвешенных штрафов.
# Усредняю штрафы и обновляю только LoRA. Градиенты между мини-батчами не накапливаю.
#
# **Почему закончилась память?** Пары шли от коротких к длинным. Все входы дополнялись до длины самого длинного в мини-батче.
# Размер матрицы токенов на шаге 500 — $16 \times 3\,051$, на шаге 1 064 — уже $16 \times 7\,162$.
# Промежуточные тензоры выросли. На обратном проходе памяти RTX 3090 не хватило.
#
# В посылке — последний сохранённый адаптер: 1 000 шагов, 8 000 из 9 307 пар, 5 часов 46 минут.
#
# ## 04 · Что изменилось после LoRA?
# **Сравниваю Qwen с адаптером и без него.** Из Train заранее отложил 2 327 запросов, на которых не обучал Qwen.
# На Validation уже сравнивал другие методы. Для Qwen выбрал 64 запроса из отложенных, затем случайно взял ещё 256 без пересечений.
#
# Даже на этих 256 запросах расчёт баллов обеих моделей занял около 48 минут.
# Здесь читаю сохранённые баллы для 8 180 кандидатов и пересчитываю только nDCG@10.

# %%
labels = pd.DataFrame({'QueryId': qids, 'DocumentId': docs, 'grade': grades})
saved = pd.read_csv('qwen-validation.csv')
rows = saved.merge(labels, on=['QueryId', 'DocumentId'], validate='one_to_one')
assert len(rows) == len(saved)
by_query = rows.sort_values('DocumentId').groupby('QueryId')
values = np.array([[ndcg10(g.grade, g.base), ndcg10(g.grade, g.lora)] for _, g in by_query])
before, after = values.T
fig.improvement(before, after)

# %% [markdown]
# **Выигрыш в среднем — 0,02588.** По запросам он неодинаков. В исходном эксперименте 95%-й интервал среднего прироста составил от +0,0121 до +0,0402.
#
# В клетках — **оценки экспертов в порядке выдачи**, а не прогнозы модели. Слева первое место.
# Эти два примера я выбрал после сравнения. Они показывают, почему среднего значения недостаточно.

# %%
texts = data_io.read_queries(data / 'vkmarco-doctrain-queries.tsv')
examples = []
for qid in (27566, 10491):
    group = by_query.get_group(qid)
    top = [group.nlargest(10, col).grade.tolist() for col in ('base', 'lora')]
    examples.append((texts[qid], top, ndcg10(group.grade, group.base),
                     ndcg10(group.grade, group.lora)))
fig.rankings(examples)

# %% [markdown]
# В первом примере в десятке теперь семь документов с максимальной оценкой вместо четырёх.
# Во втором примере лучший ответ уступил первое место менее полезному.
#
# ## 05 · Что удастся сделать без видеокарты?
# **Одна строка CatBoost — один запрос и один документ.** Для каждой строки я вычисляю 168 признаков.
# Например, у страницы «Правила возврата» длина заголовка постоянна. А число совпадений с запросом меняется.
#
# | Признаков | Что измеряю                          | Пример                                               |
# |----------:|--------------------------------------|------------------------------------------------------|
# | 53        | Совпадения с запросом                | BM25F, точная фраза, расстояние между словами        |
# | 40        | Текст и адрес страницы               | Длина заголовка, совпадение запроса с URL            |
# | 8         | Сходство с другими кандидатами       | Как часто слова страницы встречаются в их заголовках |
# | 67        | Статистика оценок по другим запросам | Доля полезных ответов с того же сайта                |
#
# **Как избежать утечки?** Делю обучающие запросы вместе со всеми их документами на 5 групп.
# Если «как вернуть билет» в группе 3, для него считаю статистику сайта по группам 1, 2, 4 и 5.
# Так собственная оценка документа не попадёт в его признаки.
#
# Например, 8 из 10 ответов с сайта получили оценку 2 или 3. В модель передаю [сглаженную долю](../REPORT.md): 58% вместо 80%.
# Для Test использую все 5 обучающих групп.

# %%
from catboost import CatBoostRegressor

boost = run / 'boost'
boost_train = solution('boost', boost, '--train')
boost_test = solution('boost', boost, '--submission_file', run / 'boost.csv')
trees = CatBoostRegressor().load_model(str(boost / 'gain_rmse.cbm'))
importance = trees.get_feature_importance(type='PredictionValuesChange', thread_count=8)
blocks = np.split(importance, [53, 93, 101])  # Порядок блоков в boost.py.
fig.features(trees.tree_count_, blocks)

# %% [markdown]
# Важность на графике показывает влияние на прогноз, **не прирост nDCG**.
#
# **Цель регрессии** — полезность документа $2^g-1$. Пример: у запроса А оценки $[1, 0]$, у Б — $[3, 0]$.
# Максимальный DCG@10 для этих запросов равен 1 и 7 соответственно. Для nDCG делим DCG на этот максимум.
#
# При одинаковой потере DCG у первого запроса nDCG снижается в 7 раз сильнее.
# Поэтому при обучении каждая строка первого запроса получает в 7 раз больший вес.
# Вес умножается на квадрат ошибки прогноза. Это приближение, не прямая оптимизация nDCG.
#
# ## 06 · Как методы ранжируют одни и те же документы?
# [Локальные результаты](../results.json) на 256 запросах из раздела 04. Для каждого метода взяты все 8 180 кандидатов.
#
# | Метод                        | nDCG@10     |
# |------------------------------|------------:|
# | Magnum, слова / основы 30/70 | 0,58759     |
# | CatBoost, 168 признаков      | 0,62471     |
# | Qwen без адаптера            | 0,62786     |
# | Qwen с LoRA                  | **0,65374** |
#
# Почему 30/70? Веса для посылки 20/80 подбирались на всём Train, включая эти 256 запросов.
# Подбор на 9 307 запросах без этих 256 дал 30/70. CatBoost взял из посылки: на этих запросах он не обучался.
#
# На Validation (2 909 запросов) CatBoost получил **0,63597** против **0,58962** у локального BM25F.
# Ниже проверяю совпадение новых CSV с исходными посылками, включая Magnum 20/80.

# %%
timings = [('magnum', lex_train, lex_test), ('boost', boost_train, boost_test)]
for method, train_s, predict_s in timings:
    path = run / f'{method}.csv'
    csv = pd.read_csv(path)
    assert np.array_equal(csv.ObjectId, objects) and np.isfinite(csv.Score).all()
    same = data_io.file_hash(path) == results['methods'][method]['csv_sha256']
    print(f'{method:7}  {len(csv):,} строк   обучение {train_s:.0f} с  '
          f'прогноз {predict_s:.0f} с   SHA-256: {"совпал" if same else "отличается"}')

# %% [markdown]
# ## 07 · Сколько стоит выигрыш в качестве?
# Общая шкала — [закрытая часть Kaggle](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/leaderboard).
# Баллы и время беру из [журнала измерений](../results.json). Это исходные запуски, а не повторные замеры выше.
# Время относится ко всему тесту. На RTX 3090 у Qwen уже были готовые токены. Оба метода на Ryzen 9 5950X читали исходные тексты.

# %%
methods = results['methods']
quality_gap = methods['qwen']['private_ndcg'] - methods['boost']['private_ndcg']
time_ratio = methods['qwen']['predict_s'] / methods['boost']['predict_s']
fig.final(methods, results['baseline_private'], quality_gap, time_ratio)

# %% [markdown]
# **Итог — 12-е место из 34 команд.** Для максимального качества я выбираю Qwen с LoRA.
# Для быстрой проверки — CatBoost: запас над BM25F сохранился и на закрытой части.
#
# [Реализация](../solution.py) · [Команды запуска](../README.md) · [Отчёт и интервалы для разностей метрик](../REPORT.md)
