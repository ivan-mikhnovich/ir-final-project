"""Draw five supplementary pages for the project defense."""

_NAVY = '#102D60'
_BLUE = '#2155A4'
_TEAL = '#007B80'
_AMBER = '#A95126'
_MUTED = '#496178'
_BORDER = '#D8E2ED'
_MINT = '#E9F5F3'
_SKY = '#EBF2FB'
_WHITE = '#FFFFFF'


def _ndcg(d):
    d.start('Сколько стоит ошибка в первой позиции?', 'Метрика · nDCG@10', appendix=True)
    d.text(48, 123, 'Один запрос, три документа. Оценка релевантности g лежит в диапазоне от 0 до 3.',
           size=18, color=_MUTED, max_width=864)
    d.text(48, 168, 'Порядок', size=16, color=_MUTED)
    centers = (288, 400, 512)
    for i, x in enumerate(centers, 1):
        d.text(x, 168, f'Место {i}', size=16, align='center', color=_MUTED)
    d.text(604, 168, 'Сумма вкладов (DCG@10)', size=16, color=_MUTED)
    docs = {'А': ('3', _TEAL, _MINT), 'Б': ('2', _BLUE, _SKY), 'В': ('0', _MUTED, _WHITE)}
    for y, caption, order, expression, value in (
        (199, 'Идеальный', 'АБВ', '7 + 3 / log₂(3)', '≈ 8,89279'),
        (269, 'Перестановка', 'БАВ', '3 + 7 / log₂(3)', '≈ 7,41651'),
    ):
        d.text(48, y + 13, caption, size=20, bold=True, color=_NAVY, max_width=179)
        for x, name in zip(centers, order):
            grade, color, fill = docs[name]
            d.box(x - 49, y, 98, 48, fill=fill, stroke=_BORDER, radius=8)
            d.text(x, y + 13, f'{name}: {grade}', size=19, bold=True, color=color,
                   align='center', max_width=88)
        d.text(604, y + 14, expression, size=19, color=_NAVY, max_width=166)
        d.text(907, y + 13, value, size=20, bold=True, color=_NAVY, align='right', max_width=137)
    d.text(48, 339, 'Вклад на месте r: (2ᵍ − 1) / log₂(r + 1). Учитываем не более десяти мест.',
           size=17, color=_MUTED, max_width=864)
    d.box(48, 386, 864, 67, fill=_MINT)
    d.text(67, 406, 'nDCG@10 = DCG / идеальный DCG', size=21, bold=True, color=_NAVY, max_width=504)
    d.text(888, 404, '1,0000  →  0,8340', size=24, bold=True, color=_TEAL,
           align='right', max_width=308)


def _losses(d):
    d.start('Что учится предсказывать модель?', 'Обучение · пара или отдельный документ', appendix=True)
    d.box(48, 123, 864, 48, fill=_SKY)
    d.text(69, 137, 'Один запрос', size=18, bold=True, color=_NAVY, max_width=224)
    d.text(321, 137, 'Документ А: оценка 3', size=18, color=_NAVY, max_width=278)
    d.text(620, 137, 'Документ Б: оценка 1', size=18, color=_NAVY, max_width=271)
    for x, fill, accent, title in ((48, _MINT, _TEAL, 'Qwen: сравнить пару'),
                                   (488, _SKY, _BLUE, 'CatBoost: оценить документ')):
        d.box(x, 195, 424, 192, fill=fill)
        d.text(x + 18, 213, title, size=22, color=accent, bold=True, max_width=388)
    d.text(66, 256, 'Нужный порядок: s(А) > s(Б)', size=19, color=_NAVY, max_width=388)
    d.text(66, 289, 'Потеря: w · softplus(s(Б) − s(А))', size=18, bold=True,
           color=_NAVY, max_width=388)
    d.text(66, 344, 'Вес пары пропорционален 2³ − 2¹ = 6.', size=16, color=_MUTED, max_width=388)
    d.text(506, 256, 'Цель: 2ᵍ − 1', size=19, color=_NAVY, max_width=388)
    d.text(506, 289, 'А → 7       Б → 1', size=21, bold=True, color=_NAVY, max_width=388)
    d.text(506, 344, 'Взвешенная регрессия, критерий RMSE.', size=16, color=_MUTED, max_width=388)
    d.text(48, 406, 'Обе модели сортируют по непрерывному баллу s, а не по классу.',
           size=20, color=_NAVY, bold=True, max_width=864)
    d.text(48, 440, 'Функции потерь отдельно от остальных различий моделей мы не сравнивали.',
           size=17, color=_MUTED, max_width=864)


def _folds(d):
    d.start('Чьи оценки попадают в признак?', 'CatBoost · защита от утечки разметки', appendix=True)
    d.text(48, 122, 'Каждый запрос со всеми кандидатами целиком входит в одну из пяти обучающих групп.',
           size=18, color=_MUTED, max_width=864)
    d.text(48, 166, 'Признаки для', size=17, bold=True, color=_NAVY)
    d.text(240, 166, 'Группы — источники оценок', size=17, bold=True, color=_NAVY)
    xs = (270, 320, 370, 420, 470)
    for i, x in enumerate(xs, 1):
        d.text(x, 195, str(i), size=16, color=_MUTED, align='center')
    for row in range(6):
        y = 229 + row * 33 + (9 if row == 5 else 0)
        test = row == 5
        d.text(48, y - 10, 'Теста' if test else f'Группы {row + 1}', size=17,
               color=_NAVY, bold=test or row == 2)
        if test:
            d.line(48, y - 23, 497, y - 23, color=_BORDER)
        for col, x in enumerate(xs):
            if row == col:
                d.line(x - 8, y, x + 8, y, color=_AMBER, width=3)
            else:
                d.dot(x, y, 6, fill=_TEAL)
    d.dot(57, 451, 5, fill=_TEAL)
    d.text(72, 441, 'берём оценки', size=16, color=_MUTED)
    d.line(251, 451, 265, 451, color=_AMBER, width=3)
    d.text(278, 441, 'исключаем', size=16, color=_MUTED)
    d.box(528, 166, 384, 285, fill=_MINT)
    d.text(548, 186, 'Пример: сглаженная доля', size=20, bold=True, color=_TEAL, max_width=344)
    d.text(548, 216, 'оценок ≥ 2 у того же хоста', size=19, color=_NAVY, max_width=344)
    d.text(548, 265, 'Для группы 3', size=17, color=_TEAL, bold=True, max_width=344)
    d.text(548, 292, 'Считаем по группам 1, 2, 4 и 5.', size=17, color=_NAVY, max_width=344)
    d.line(548, 328, 892, 328, color=_BORDER)
    d.text(548, 347, 'Для нового запроса', size=17, color=_TEAL, bold=True, max_width=344)
    d.text(548, 374, 'Читаем сохранённую статистику', size=17, color=_NAVY, max_width=344)
    d.text(548, 399, 'всех пяти групп. Метки не нужны.', size=17, color=_NAVY, max_width=344)


def _validation(d):
    d.start('Какие результаты можно сравнивать?', 'Проверка · средняя nDCG@10 по запросам', appendix=True)
    panels = ((48, _SKY, _BLUE, 'Внешняя проверка', '2 909 запросов'),
              (488, _MINT, _TEAL, 'Внутренняя проверка Qwen', '256 новых запросов'))
    for x, fill, accent, heading, count in panels:
        d.box(x, 125, 424, 268, fill=fill)
        d.text(x + 18, 143, heading, size=22, color=accent, bold=True, max_width=388)
        d.text(x + 18, 178, count, size=17, color=_MUTED, max_width=388)
        d.line(x + 18, 212, x + 406, 212, color=_BORDER)
    for x, items in (
        (48, (('BM25F', '0,589623'), ('Лексическая смесь', '0,594996'), ('CatBoost', '0,635970'))),
        (488, (('Qwen без адаптера', '0,627864'), ('Qwen с LoRA', '0,653743'))),
    ):
        for i, (name, value) in enumerate(items):
            y = 228 + 35 * i
            d.text(x + 18, y, name, size=19, color=_NAVY, max_width=249)
            d.text(x + 406, y, value, size=19, color=_NAVY, bold=True, align='right', max_width=125)
    d.text(66, 354, 'Qwen на этих запросах не проверяли.', size=16, color=_MUTED, max_width=388)
    d.text(506, 315, 'Прирост: +0,025879', size=19, bold=True, color=_TEAL, max_width=388)
    d.text(506, 353, '95%-й интервал: [+0,012097; +0,040161]', size=16, color=_NAVY, max_width=388)
    d.text(48, 413, 'Сравниваем методы внутри панели, где запросы одни и те же.', size=20, color=_NAVY,
           bold=True, max_width=864)
    d.text(48, 443, 'Итог всех трёх посылок сравниваем на закрытой части Kaggle.',
           size=17, color=_MUTED, max_width=864)


def _reproduction(d):
    d.start('Как повторить результат на CPU?', 'Воспроизведение · из корня репозитория', appendix=True)
    d.text(48, 123, 'Данные соревнования — в data/. Установка окружения: make sync-boost.',
           size=18, color=_MUTED, max_width=864)
    for x, heading, color, fill, command, file_label, artifact, time in (
        (48, 'Сохранённая модель', _TEAL, _MINT, 'make predict-boost', 'CSV для 63 546 кандидатов',
         'data/submission-boost.csv', '131,97 с'),
        (488, 'Обучение с нуля', _BLUE, _SKY, 'make train-boost', 'Новая модель и таблицы статистики',
         'data/models/boost-trained/', '≈ 5 мин'),
    ):
        d.box(x, 169, 424, 195, fill=fill)
        d.text(x + 18, 185, heading, size=20, bold=True, color=color, max_width=388)
        d.text(x + 18, 225, command, size=22, bold=True, color=_NAVY, max_width=260)
        d.text(x + 406, 227, time, size=20, bold=True, color=color, align='right', max_width=107)
        d.arrow(x + 29, 264, x + 29, 285, color=color, width=2)
        d.text(x + 18, 296, file_label, size=16, color=_MUTED, max_width=388)
        d.text(x + 18, 322, artifact, size=18, color=_NAVY, max_width=388)
    d.text(48, 380, 'Ryzen 9 5950X, восемь процессов. Исходный замер обучения (309,62 с) включал проверку.',
           size=16, color=_NAVY, max_width=864)
    d.text(48, 409, 'make train-boost только обучает. Чтобы получить CSV с новой моделью:',
           size=16, color=_MUTED, max_width=864)
    d.text(48, 438, 'make predict-boost BOOST_MODEL=data/models/boost-trained',
           size=17, bold=True, color=_TEAL, max_width=864)


def build(d):
    """Append the reserve pages in navigation order."""
    _ndcg(d)
    _losses(d)
    _folds(d)
    _validation(d)
    _reproduction(d)
