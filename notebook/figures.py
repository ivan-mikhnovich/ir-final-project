"""Draw static, high-resolution PNG outputs for the VK MARCO notebook."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from IPython.display import Image as OutputImage
from IPython.display import display
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

W, SCALE = 980, 2
NAVY, BLUE, TEAL = '#112E5B', '#205BAA', '#007672'
TEXT, MUTED, GRID = '#18385D', '#465F7B', '#CEDDEA'
PALE, SKY, MINT, WHITE = '#F5F8FC', '#E4EEFC', '#DCF4EC', '#FFFFFF'
RUST, PEACH = '#A33F23', '#FFE9DC'


def number(value, places=5, *, sign=False):
    return format(value, f'{"+" if sign else ""}.{places}f').replace('.', ',').replace('-', '−')


def count(n):
    return f'{n:,}'.replace(',', ' ')


@lru_cache(maxsize=32)
def _font(size, bold):
    filename = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(Path(get_data_path()) / 'fonts/ttf' / filename), size * SCALE)


class Panel:
    def __init__(self, height):
        self.image = Image.new('RGB', (W * SCALE, height * SCALE), WHITE)
        self.draw = ImageDraw.Draw(self.image)
        self.box(0, 0, W, height, PALE, 18)

    def box(self, x, y, w, h, color, radius=9):
        self.draw.rounded_rectangle((x*SCALE, y*SCALE, (x+w)*SCALE, (y+h)*SCALE),
                                    radius=radius*SCALE, fill=color)

    def line(self, points, color=GRID, width=2):
        self.draw.line([(x*SCALE, y*SCALE) for x, y in points], fill=color,
                       width=width*SCALE, joint='curve')

    def dot(self, x, y, r, color):
        self.draw.ellipse(((x-r)*SCALE, (y-r)*SCALE, (x+r)*SCALE, (y+r)*SCALE), fill=color)

    def text(self, x, y, text, size=19, color=TEXT, bold=False, align='l', limit=None):
        font = _font(size, bold)
        if limit and font.getlength(text) > limit*SCALE:
            size = int(size * limit * SCALE / font.getlength(text))
            font = _font(size, bold)
        self.draw.text((x*SCALE, y*SCALE), text, fill=color, font=font, anchor=align+'m')

    def show(self, description):
        out = BytesIO()
        self.image.save(out, format='PNG')
        display(OutputImage(data=out.getvalue(), format='png', width=W,
                            height=self.image.height // SCALE, alt=description))


def task(train, validation, test, candidates):
    p = Panel(278)
    p.box(0, 0, 350, 187, NAVY, 18)
    p.dot(45, 39, 12, '#7FDDD4')
    p.dot(45, 39, 9, NAVY)
    p.line([(54, 48), (63, 57)], '#7FDDD4', 3)
    p.text(78, 41, 'УЧЕБНЫЙ ПРИМЕР', 16, '#A6F0DF', True)
    p.text(26, 94, 'Как вернуть билет?', 26, WHITE, True)
    p.text(26, 143, 'Кандидаты уже известны', 19, '#D6EBFF')
    p.text(380, 24, 'До сортировки', 18, MUTED, True)
    p.text(738, 24, 'После', 18, MUTED, True)
    for i, (name, grade, pos) in enumerate([('Обмен билета', 2, 1), ('Правила возврата', 3, 0), ('Расписание', 0, 2)]):
        y, dest = 66 + 46*i, 66 + 46*pos
        ink, fill = (TEAL, MINT) if grade == 3 else (BLUE, SKY)
        p.line([(604, y), (711, dest)], ink if grade == 3 else '#96B6D7', 3)
        p.dot(711, dest, 4, ink)
        for left, top in [(370, y), (722, dest)]:
            p.box(left, top-19, 229, 38, fill, 8)
            p.text(left+10, top, name, 18, ink, grade == 3, limit=174)
            p.dot(left+207, top, 14, WHITE)
            p.text(left+207, top, str(grade), 17, ink, True, 'm')
    for i, (n, label) in enumerate([(train, 'Train · запросы'), (validation, 'Validation · запросы'),
                                    (test, 'Test · запросы'), (candidates, 'Test · пары')]):
        x = 25 + i*239
        p.text(x, 218, count(n), 25, TEAL if i < 2 else NAVY, True)
        p.text(x, 252, label, 17, MUTED)
    p.show('Запрос о возврате билета. Страница с оценкой три обгоняет страницу с оценкой два. ' +
           f'Train: {train} запросов. Validation: {validation} запросов. Test: {test} запросов и {candidates} пар.')


def lexical(weight, outer):
    p = Panel(237)
    p.text(24, 31, 'Как складывается балл BM25F', 21, NAVY, True)
    split = 24 + round((1-weight)*932)
    p.box(24, 60, split-26, 53, BLUE, 9)
    p.box(split+2, 60, 954-split, 53, TEAL, 9)
    p.text(39, 86, f'{1-weight:.0%}  ·  слова', 20, WHITE, True)
    p.text(split+19, 86, f'{weight:.0%}  ·  основы слов', 21, WHITE, True)
    scores = outer['ndcg']
    p.text(25, 143, f'Validation  /  {count(outer["holdout_queries"])} запросов', 17, MUTED, True)
    for i, (label, key) in enumerate([('BM25F', 'bm25f'), ('Смесь 50/50', 'magnum_50_50'),
                                      ('Смесь 20/80', 'magnum')]):
        x = 25 + 312*i
        p.text(x, 192, label, 18, MUTED)
        p.text(x+272, 192, number(scores[key], 6), 23, TEAL if i == 2 else NAVY, True, 'r')
    p.show('Вес основ слов и значения nDCG@10 из локальной проверки трёх лексических методов.')


def pairwise(margin, loss, checkpoint, rank):
    p = Panel(265)
    p.text(24, 30, 'Ошибка на паре', 21, NAVY, True)
    p.text(535, 30, 'ln(1 + exp(−Δ))', 18, MUTED, False, 'r')
    x = 294 + 60 * margin
    y = 201 - 34 * loss
    p.line([(54, 56), (54, 201), (534, 201)], MUTED)
    p.line([(294, 56), (294, 201)])
    for tick in (0, 2, 4):
        p.text(39, 201-34*tick, str(tick), 15, MUTED, align='r')
    mid = len(x)//2
    p.line(zip(x[:mid+1], y[:mid+1]), RUST, 4)
    p.line(zip(x[mid:], y[mid:]), TEAL, 4)
    for gap in (-2, 0, 2):
        i = int(np.argmin(abs(margin-gap)))
        ink = RUST if gap < 0 else TEAL if gap > 0 else NAVY
        p.dot(x[i], y[i], 6, ink)
        p.text(x[i], y[i]-23, number(loss[i], 2), 17, ink, True, 'm')
        p.text(x[i], 218, str(gap).replace('-', '−'), 15, MUTED, align='m')
    p.text(294, 246, 'Δ = балл лучшего − балл худшего', 17, TEXT, True, 'm')
    p.box(572, 14, 394, 237, NAVY, 15)
    p.text(594, 45, 'Qwen3-Reranker · 0.6B', 22, WHITE, True)
    p.text(594, 88, f'LoRA  /  ранг {rank}', 21, '#91EDDC', True)
    p.text(594, 122, f'До {count(checkpoint["max_length"])} токенов на вход', 19, WHITE)
    steps, pairs_per_step = checkpoint['updates'], 8
    p.text(594, 157, f'{count(steps)} шагов × {pairs_per_step} пар = {count(steps * pairs_per_step)} пар',
           19, WHITE, True, limit=350)
    p.line([(594, 185), (941, 185)], '#51719F', 1)
    p.text(594, 219, 'Test: балл на каждый документ', 19, '#DBE9FF')
    p.show('Один шаг — один мини-батч из восьми пар. Чем выше балл лучшего документа относительно худшего, тем меньше штраф.')


def improvement(base, adapter):
    d = np.sort(adapter - base)
    p = Panel(270)
    p.text(24, 32, f'{len(d)} запросов  /  nDCG@10', 20, NAVY, True)
    p.text(953, 32, f'{number(base.mean(), 4)}  →  {number(adapter.mean(), 4)}     {number(d.mean(), 4, sign=True)}',
           23, TEAL, True, 'r')
    x0, x1, center = 70, 951, 145
    for step in (-.4, 0., .4):
        y = center - 177 * step
        p.line([(x0, y), (x1, y)], MUTED if step == 0 else GRID, 1)
        p.text(56, y, number(step, 1) if step else '0', 16, MUTED, align='r')
    for x, delta in zip(np.linspace(x0, x1, len(d)), d, strict=True):
        if delta:
            p.line([(x, center), (x, center-177*delta)], TEAL if delta > 0 else RUST, 3)
    p.text(76, 96, f'{(d < 0).sum()} хуже', 20, RUST, True)
    p.text(x1, 191, f'{(d > 0).sum()} лучше', 20, TEAL, True, 'r')
    p.text(470, 179, f'{(d == 0).sum()} без изменений', 16, MUTED, align='m')
    p.text(490, 247, 'Один столбец — один запрос. Слева направо растёт разница «с LoRA − без LoRA».', 17, MUTED, align='m')
    p.show(f'Распределение изменений nDCG@10: {(d > 0).sum()} побед, {(d < 0).sum()} поражений, {(d == 0).sum()} ничьих.')


def rankings(examples):
    p = Panel(335)
    p.text(24, 24, 'Позиция', 17, MUTED, True)
    for j in range(10):
        p.text(189 + 65*j, 24, str(j+1), 16, MUTED, True, 'm')
    p.text(946, 24, 'nDCG@10', 17, MUTED, True, 'r')
    for i, (query, top, base, lora) in enumerate(examples):
        t = 61 + i*141
        p.text(24, t, f'«{query}»', 20, NAVY, True, limit=765)
        ink = TEAL if lora > base else RUST
        p.text(946, t, number(lora-base, 4, sign=True), 20, ink, True, 'r')
        for k, (title, scores, metric) in enumerate(zip(['Без LoRA', 'С LoRA'], top, [base, lora], strict=True)):
            y = t + 42 + k*44
            p.text(24, y, title, 18, NAVY, True)
            for j, grade in enumerate(scores):
                x = 189 + 65*j
                p.box(x-29, y-18, 58, 36, ('#E4EAF0', '#BEDDF2', '#3575A0', '#00736D')[grade], 7)
                p.text(x, y, str(grade), 20, WHITE if grade >= 2 else NAVY, True, 'm')
            p.text(946, y, number(metric, 4), 20, ink if k else NAVY, True, 'r')
    p.show('Оценки экспертов в двух реальных выдачах до и после дообучения. Тёмные клетки — более полезные документы.')


def features(trees, blocks):
    p = Panel(280)
    p.text(22, 32, f'{trees} деревьев  /  {sum(map(len, blocks))} признаков', 22, NAVY, True)
    p.text(954, 32, 'Суммарная важность по группам', 18, MUTED, True, 'r')
    names = ['Лексика', 'Документ и URL', 'Сходство с соседями', 'Статистика оценок']
    colors = [BLUE, '#4679A3', '#906728', TEAL]
    for i, (label, color, items) in enumerate(zip(names, colors, blocks, strict=True)):
        y = 86 + i * 51
        p.box(22, y-17, 51, 34, color, 7)
        p.text(47, y, str(len(items)), 17, WHITE, True, 'm')
        p.text(90, y, label, 19, TEXT, True)
        p.box(345, y-9, 509, 18, '#E0E9F1')
        p.box(345, y-9, 509*items.sum()/100, 18, color)
        p.text(954, y, number(items.sum(), 1) + ' %', 20, color, True, 'r')
    p.show('Сумма важностей PredictionValuesChange по четырём блокам признаков обученного CatBoost.')


def final(methods, baseline, gap, ratio):
    p = Panel(334)
    p.text(22, 30, 'Метод', 18, MUTED, True)
    p.text(224, 30, 'nDCG@10  /  закрытая часть', 19, NAVY, True)
    p.text(955, 30, 'CSV  /  весь тест', 18, MUTED, True, 'r')

    def x(metric):
        return 225 + (metric - .59) * 461 / .08

    for tick in [.59, .61, .63, .65, .67]:
        p.line([(x(tick), 58), (x(tick), 228)], GRID, 1)
        p.text(x(tick), 247, number(tick, 2), 16, MUTED, align='m')
    for y in range(59, 228, 10):
        p.line([(x(baseline), y), (x(baseline), y+5)], '#A37142', 2)
    labels = [('BM25F', None, MUTED), ('Magnum Opus', 'magnum', BLUE),
              ('CatBoost', 'boost', TEAL), ('Qwen + LoRA', 'qwen', NAVY)]
    for i, (label, key, color) in enumerate(labels):
        y = 77 + 44*i
        value = methods[key]['private_ndcg'] if key else baseline
        p.text(22, y, label, 19, color, True)
        if key:
            p.line([(x(baseline), y), (x(value), y)], color, 3)
            hours, leftover = divmod(round(methods[key]['predict_s']), 3600)
            minutes, seconds = divmod(leftover, 60)
            duration = f'{hours} ч {minutes} мин' if hours else f'{minutes} мин' + (f' {seconds} с' if seconds else '')
            p.text(955, y, duration, 19, color, True, 'r')
        else:
            p.text(955, y, '—', 19, MUTED, align='r')
        p.dot(x(value), y, 8, color)
        p.text(801, y, number(value), 20, color, True, 'r')
    p.box(12, 272, 956, 50, NAVY, 11)
    p.text(490, 297, f'Qwen против CatBoost:    {number(gap, sign=True)} nDCG@10    ·    в {number(ratio, 1)} раза дольше',
           20, WHITE, True, 'm')
    p.show('Закрытый тест Kaggle и время на полный CSV. Qwen точнее, CatBoost быстрее.')
