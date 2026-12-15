# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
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
# У документа есть **оценка эксперта** от нуля до трёх, а модель выдаёт произвольный **балл**.
# Kaggle сортирует по баллу, затем сравнивает порядок с идеальным. Чем выше документ, тем больше вес его полезности.
#
# Метрика nDCG@10 — отношение суммы вкладов в первой десятке к идеальной сумме.
# Итог усредняю по запросам. Из 14 543 размеченных запросов проекта откладываю 2 909 целиком для внешней проверки.
# Они не участвуют в обучении. Тест Kaggle — отдельный набор.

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
# вторую — по основам. Вес выбираю по nDCG на обучающих запросах.
# Ниже запускаю `solution.py` на всём корпусе. Для сравнения беру сохранённые результаты внешней проверки.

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
# Qwen3-Reranker-0.6B читает запрос с **одним** документом. Балл — разность логитов `yes` и `no`.
# Я зафиксировал веса модели и обучал только адаптер LoRA. Для каждого запроса выбрал одну пару с разными оценками.
#
# Чем сильнее менее полезный документ опережает более полезный, тем больше штраф. На графике вес пары равен единице.
# При обучении вес пропорционален разнице полезностей.

# %%
model = root / 'models/qwen3-reranker-0.6b-step1000'
checkpoint = json.loads((model / 'checkpoint.json').read_text())
adapter = json.loads((model / 'adapter_config.json').read_text())
margin = np.linspace(-4, 4, 161)  # Балл лучшего документа минус балл худшего.
loss = np.logaddexp(0, -margin)
fig.pairwise(margin, loss, checkpoint, adapter['r'])

# %% [markdown]
# В посылке — адаптер шага 1000. До него обучение заняло пять часов 46 минут на RTX 3090.
# На шаге 1064 закончилась видеопамять. В исходном запуске более поздних весов не сохранилось.
# По качеству шаг не выбирал. На тесте пары не нужны.
#
# ## 04 · Что изменилось после LoRA?
# **Без повторного запуска Qwen.** Читаю сохранённые баллы двух версий модели. Оценки экспертов беру из обучающего файла.
# Сравниваю одни и те же 256 внутренних проверочных запросов, которые не участвовали в дообучении.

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
# **CatBoost** предсказывает полезность $2^g-1$ по 168 признакам. Обучаю регрессию с весами, обратно пропорциональными идеальному DCG@10 запроса.
#
# Например, как часто страницы сайта получали оценку не ниже двух? Чтобы не подсмотреть ответ, делю обучающие запросы на пять групп.
# Для каждой группы считаю статистику по остальным четырём. Для теста использую все пять.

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
# Восемь признаков сходства описывают, как часто слова страницы встречаются в заголовках других кандидатов.
# Важность показывает влияние признаков на прогноз деревьев. **Это не прирост nDCG** при добавлении признаков.
#
# ## 06 · Совпали ли новые прогнозы с посылками?
# На 2 909 внешних запросах CatBoost получил **0,63597** против **0,58962** у локального BM25F.
# Qwen проверяли на другом наборе: напрямую сравнивать эти локальные оценки нельзя.
#
# Для обоих CPU-методов сопоставлю новые CSV с отправленными файлами. Проверяю порядок объектов, конечность баллов и SHA-256.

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
