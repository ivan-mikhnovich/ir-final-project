# /// script
# requires-python = ">=3.12"
# dependencies = ["reportlab==4.4.4"]
# ///
"""Build the defense PDF and the report figure with uv run presentation/build.py."""

import json
from math import atan2, cos, sin
from pathlib import Path
from subprocess import check_output

from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

import appendix

HERE = Path(__file__).resolve().parent
REPO = 'https://github.com/ivan-mikhnovich/ir-final-project'
W, H = 960, 540
MAIN, RESERVE = 7, 5
NAVY, INK, TEAL, BLUE = '#102D60', '#173253', '#007B80', '#2155A4'
MUTED, LINE, ICE, MINT, WHITE = '#496178', '#D8E2ED', '#EBF2FB', '#E9F5F3', '#FFFFFF'
FONTS = ('DejaVu Sans', 'DejaVu Sans Bold')


def register_fonts():
    for variant, name in zip(('Book', 'Bold'), FONTS, strict=True):
        family, path = check_output(['fc-match', '-f', '%{family}\n%{file}',
                                    f'DejaVu Sans:style={variant}'], text=True).splitlines()
        if 'DejaVu Sans' not in family.split(','):
            raise RuntimeError('Install the DejaVu Sans font family before building the slides.')
        pdfmetrics.registerFont(TTFont(name, path))


class Deck:
    def __init__(self):
        self.c = Canvas(str(HERE / 'slides.pdf'), pagesize=(W, H), pageCompression=1, invariant=1)
        self.c.setTitle('VK MARCO: как упорядочить поисковую выдачу')
        self.c.setAuthor('Иван Михнович')
        self.c.setSubject('Три метода переранжирования документов. Финальный проект ВШЭ.')
        self.page = 0

    def text(self, x, top, value, *, size=18, color=INK, bold=False, align='left', max_width=None):
        value = str(value)
        font = FONTS[bold]
        width = pdfmetrics.stringWidth(value, font, size)
        left = x - {'left': 0, 'center': width / 2, 'right': width}[align]
        if (max_width is not None and width > max_width + .1) or left < -.1 or left + width > W + .1:
            raise ValueError(f'Page {self.page}: {value!r} is {width:.1f} pt wide at x={x} (limit {max_width}).')
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(left, H - top - size * .85, value)

    def box(self, x, y, w, h, *, fill=WHITE, stroke=None, radius=14):
        self.c.setFillColor(HexColor(fill))
        if stroke:
            self.c.setStrokeColor(HexColor(stroke))
            self.c.setLineWidth(1)
        self.c.roundRect(x, H - y - h, w, h, radius, stroke=int(bool(stroke)), fill=1)

    def gradient(self, x, y, w, h, colors, radius=20):
        c = self.c
        c.saveState()
        path = c.beginPath()
        path.roundRect(x, H - y - h, w, h, radius)
        c.clipPath(path, stroke=0)
        c.linearGradient(x, H - y, x + w, H - y - h, [HexColor(v) for v in colors])
        c.restoreState()

    def line(self, x1, y1, x2, y2, *, color=LINE, width=1.5, dash=None):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.setDash(dash or [])
        self.c.line(x1, H - y1, x2, H - y2)
        self.c.setDash([])

    def dot(self, x, y, r, *, fill=TEAL):
        self.c.setFillColor(HexColor(fill))
        self.c.circle(x, H - y, r, fill=1, stroke=0)

    def arrow(self, x1, y1, x2, y2, *, color=TEAL, width=2):
        self.line(x1, y1, x2, y2, color=color, width=width)
        angle = atan2(y2 - y1, x2 - x1)
        for turn in (-.48, .48):
            self.line(x2, y2, x2 - 9 * cos(angle + turn), y2 - 9 * sin(angle + turn), color=color, width=width)

    def link(self, x, y, w, h, *, page=None):
        rect = (x, H - y - h, x + w, H - y)
        if page:
            self.c.linkRect('', f'p{page}', Rect=rect, relative=0, thickness=0)
        else:
            self.c.linkURL(REPO, rect, relative=0, thickness=0)

    def start(self, title, kicker, *, appendix=False, cover=False):
        if self.page:
            self.c.showPage()
        self.page += 1
        n = self.page
        label = f'А{n - MAIN} / {RESERVE}' if appendix else f'{n:02d} / {MAIN:02d}'
        self.c.bookmarkPage(f'p{n}')
        self.c.addOutlineEntry(f'{label.split(" /")[0]}  {title}', f'p{n}')
        self.c.drawImage(str(HERE / 'hse-mark.png'), 43, H - 55, 37, 37)
        self.text(93, 30, kicker, size=13, color=TEAL, bold=True)
        self.text(912, 30, label, size=14, color=MUTED, align='right', bold=True)
        if not cover:
            size = min(33, 864 / pdfmetrics.stringWidth(title, FONTS[1], 1))
            self.text(48, 69, title, size=size, bold=True, color=NAVY, max_width=864)
        self.line(48, 516, 912, 516, color=LINE, width=2)
        if not appendix:
            self.line(48, 516, 48 + 864 * n / MAIN, 516, color=TEAL, width=3)
        self.text(48, 490, 'ВШЭ   /   ИНФОРМАЦИОННЫЙ ПОИСК', size=11, color=MUTED, bold=True)
        if appendix:
            self.text(912, 489, '←   К выводам', size=13, color=TEAL, align='right', bold=True)
            self.link(775, 478, 137, 34, page=MAIN)
        else:
            self.text(912, 490, 'VK MARCO   /   2026', size=11, color=MUTED, align='right', bold=True)


def cover(d):
    d.start('Как упорядочить поисковую выдачу', 'ФИНАЛЬНЫЙ ПРОЕКТ   /   VK MARCO', cover=True)
    d.text(48, 110, 'Как упорядочить', size=47, color=NAVY, bold=True)
    d.text(48, 170, 'поисковую выдачу', size=44, color=NAVY, bold=True)
    d.text(50, 259, 'Три способа поставить релевантный', size=22)
    d.text(50, 291, 'документ выше. Два критерия:', size=22)
    d.text(50, 324, 'качество и время расчёта.', size=22, color=TEAL, bold=True)
    d.line(50, 395, 114, 395, color=TEAL, width=3)
    d.text(50, 413, 'Иван Михнович', size=19, bold=True)
    d.text(50, 444, 'Защита проекта  ·  16 декабря 2026', size=15, color=MUTED)

    d.gradient(565, 84, 347, 377, [NAVY, '#124A83', '#007C81'])
    d.text(593, 116, 'ОДИН ЗАПРОС', size=13, color='#B9F0ED', bold=True)
    d.text(593, 151, 'Кандидаты', size=17, color=WHITE, bold=True)
    d.text(885, 151, 'Выдача', size=17, color=WHITE, bold=True, align='right')
    heights = (216, 278, 340)
    for i, (new_pos, color) in enumerate(((1, '#BFD9FC'), (2, '#91B7D2'), (0, '#6EF0D3'))):
        d.line(627, heights[i], 844, heights[new_pos], color=color, width=3)
    for i, (old, new) in enumerate(zip('АБВ', 'ВАБ', strict=True)):
        y = heights[i]
        for x, letter in ((612, old), (860, new)):
            fill = '#A8F0DE' if letter == 'В' else '#E4EEFC'
            d.box(x - 20, y - 18, 40, 36, fill=fill, radius=10)
            d.text(x, y - 12, letter, size=21, bold=True, color=NAVY, align='center')
    d.text(593, 408, 'Те же документы, другой порядок.', size=15, color=WHITE)


def evaluation(d):
    d.start('Один запрос — один список', 'ПОСТАНОВКА   /   ПРОВЕРКА')
    for x, label, detail in ((48, 'Запрос', 'текст пользователя'), (348, 'Кандидаты', 'список уже задан'),
                             (648, 'Первые десять', 'метрика nDCG@10')):
        d.box(x, 137, 264, 96, fill=MINT if x == 648 else ICE)
        d.text(x + 20, 157, label, size=23, bold=True, color=TEAL if x == 648 else NAVY)
        d.text(x + 20, 196, detail, size=16, color=MUTED)
        if x != 648:
            d.arrow(x + 272, 184, x + 291, 184)
    d.text(48, 279, '14 543 размеченных запроса', size=23, bold=True, color=NAVY)
    d.box(48, 327, 421, 24, fill=BLUE, radius=6)
    d.box(472, 327, 105, 24, fill='#89C7C8', radius=6)
    d.text(48, 367, '11 634', size=24, bold=True, color=BLUE)
    d.text(48, 406, 'для разработки моделей', size=16, color=MUTED)
    d.text(472, 367, '2 909', size=24, bold=True, color=TEAL)
    d.text(472, 406, 'для проверки', size=16, color=MUTED)
    d.box(639, 278, 273, 164, fill='#F5F8FC', stroke=LINE)
    d.text(660, 300, 'ОТДЕЛЬНЫЙ ТЕСТ KAGGLE', size=13, color=MUTED, bold=True)
    d.text(660, 335, '2 000 запросов', size=23, color=NAVY, bold=True)
    d.text(660, 380, '63 546 кандидатов', size=18)
    d.text(660, 412, 'Оценок в файлах нет.', size=15, color=MUTED)
    d.text(48, 449, 'Корпус: 1 258 656 документов.', size=15, color=MUTED)


def lexical(d, outer):
    d.start('Magnum Opus: перенос решения из ДЗ №2', 'ПОСЫЛКА 01   /   ЛЕКСИКА')
    d.text(48, 129, 'Так я в шутку назвал своё лучшее решение в публичной таблице ДЗ №2.', size=19)
    d.text(48, 158, 'На закрытой части той домашней работы оно заметно опустилось в рейтинге.', size=18, color=MUTED)
    d.box(48, 262, 178, 76, fill=ICE)
    d.text(137, 277, 'Запрос', size=20, bold=True, align='center', color=NAVY)
    d.text(137, 308, '+ документ', size=16, align='center')
    for y, title, detail, weight, tint in ((218, 'Слова целиком', 'Исправляем опечатки', '0,20', BLUE),
                                         (331, 'Основы слов', '«книга» и «книги» → книг', '0,80', TEAL)):
        d.arrow(232, 300, 293, y + 39, color=tint)
        d.box(302, y, 299, 81, fill=ICE if tint == BLUE else MINT)
        d.text(320, y + 13, title, size=21, bold=True, color=tint)
        d.text(320, y + 48, detail, size=15, color=MUTED)
        d.text(621, y + 19, '× ' + weight, size=20, color=tint, bold=True)
        d.arrow(701, y + 42, 752, 302, color=tint)
    d.box(760, 262, 152, 78, fill=NAVY)
    d.text(836, 279, 'Сумма', size=23, bold=True, align='center', color=WHITE)
    d.text(836, 312, 'двух BM25F', size=15, align='center', color='#D5EBFF')
    delta = outer['ndcg']['magnum'] - outer['ndcg']['magnum_50_50']
    gain = f'{delta:+.5f}'.replace('.', ',')
    d.text(48, 448, f'Проверка: {gain} к смеси 50/50. Убедительного выигрыша нет.',
           size=19, color=NAVY, bold=True, max_width=864)


def neural(d, check):
    d.start('Qwen учится выбирать из пары', 'ПОСЫЛКА 02   /   НЕЙРОСЕТЬ')
    d.text(48, 126, 'Пример запроса: «Как вернуть билет?»', size=21, bold=True, color=NAVY)
    for y, title, caption, tint, color in (
        (184, 'Правила возврата', 'более релевантный документ', MINT, TEAL),
        (278, 'Продажа билетов', 'менее релевантный документ', ICE, BLUE),
    ):
        d.box(48, y, 245, 60, fill=tint)
        d.text(171, y + 8, title, size=19, bold=True, align='center', color=color)
        d.text(171, y + 37, caption, size=14, align='center', color=MUTED)
        d.arrow(301, y + 30, 351, y + 30, color=color)
    d.gradient(360, 178, 272, 166, [NAVY, '#15587E'])
    d.text(496, 202, 'Qwen3-Reranker', size=22, color=WHITE, bold=True, align='center')
    d.text(496, 241, 'База 0.6B заморожена', size=16, color='#E0EDFF', align='center')
    d.line(397, 279, 595, 279, color='#8CB4CC', width=1)
    d.text(496, 298, 'Обучается только LoRA', size=16, color='#B8F4DE', bold=True, align='center')
    for y, score, color in ((214, 's+', TEAL), (308, 's−', BLUE)):
        d.arrow(640, y, 690, y, color=color)
        d.text(709, y - 17, score, size=26, bold=True, color=color)
    d.text(770, 221, 'Цель:', size=17, color=MUTED)
    d.text(770, 257, 's+ > s−', size=28, color=NAVY, bold=True)
    d.line(48, 379, 912, 379)
    delta = check['ndcg']['qwen'] - check['ndcg']['base']
    for x, value, label in ((48, 'До 8 192 токенов', 'весь вход с инструкцией'),
                            (349, '1 000 шагов', 'обработано 8 000 пар'),
                            (618, f'{delta:+.4f} nDCG@10'.replace('.', ','), f'к базе на {check["queries"]} запросах')):
        d.text(x, 400, value, size=22, color=TEAL if x == 618 else NAVY, bold=True, max_width=290)
        d.text(x, 438, label, size=16, color=MUTED, max_width=290)


def boosting(d):
    d.start('CatBoost: 168 признаков без нейросети', 'ПОСЫЛКА 03   /   БУСТИНГ НА CPU')
    d.text(48, 127, 'Цель — полезность 2ᵍ − 1. Оценкам от нуля до трёх соответствуют 0, 1, 3 и 7.', size=19,
           max_width=864)
    groups = ((53, 'Слова и основы', 'BM25F, фразы', BLUE), (40, 'Документ и URL', 'заголовок, адрес', '#4774A1'),
              (8, 'Другие кандидаты', 'сходство внутри списка', '#927045'), (67, 'Статистика оценок', 'слова, сайты, разделы', TEAL))
    x = 48
    for n, _, _, color in groups:
        width = 864 * n / 168
        d.box(x, 187, width - 2, 16, fill=color, radius=4)
        x += width
    for i, (n, title, detail, color) in enumerate(groups):
        x = 48 + 218 * i
        d.text(x, 223, n, size=36, color=color, bold=True)
        d.text(x, 277, title, size=17, color=NAVY, bold=True)
        d.text(x, 309, detail, size=15, color=MUTED)
    d.box(48, 367, 864, 80, fill=MINT)
    d.text(71, 384, '420 деревьев', size=24, bold=True, color=TEAL)
    d.arrow(299, 407, 354, 407, color=TEAL)
    d.text(377, 385, 'Один числовой скор на документ', size=22, bold=True, color=NAVY)
    d.text(71, 419, 'Оценки самого запроса не участвуют в расчёте его признаков при обучении.', size=15, color=INK)


def quality_chart(data):
    w, h = 864, 263
    chart = Drawing(w, h)
    col = HexColor
    chart.add(Rect(0, 0, w, h, rx=14, ry=14, fillColor=col('#F7FAFD'), strokeColor=None))

    def label(x, y, s, size=15, color=INK, bold=False, align='start'):
        chart.add(String(x, y, s, fontName=FONTS[bold], fontSize=size, fillColor=col(color), textAnchor=align))

    def xpos(score):
        return 180 + (score - .58) * (420 / .09)

    label(18, 235, 'Метод', 14, MUTED, True)
    label(180, 235, 'nDCG@10 · закрытая часть Kaggle', 15, NAVY, True)
    label(844, 235, 'CSV · весь тест', 15, NAVY, True, 'end')
    for t in (.58, .60, .62, .64, .66):
        x = xpos(t)
        chart.add(Line(x, 56, x, 203, strokeColor=col('#D9E5EE'), strokeWidth=.9))
        label(x, 36, f'{t:.2f}'.replace('.', ','), 13, MUTED, align='middle')
    baseline = data['baseline_private']
    b = xpos(baseline)
    chart.add(Line(b, 55, b, 203, strokeColor=col('#97623C'), strokeWidth=2, strokeDashArray=[4, 3]))
    for y, key, name, color in ((178, 'magnum', 'Magnum Opus', '#4E7196'), (126, 'qwen', 'Qwen + LoRA', BLUE), (74, 'boost', 'CatBoost', TEAL)):
        m = data['methods'][key]
        value = m['private_ndcg']
        label(18, y - 6, name, 17, color, True)
        chart.add(Circle(xpos(value), y, 7, fillColor=col(color), strokeColor=col(WHITE), strokeWidth=1.3))
        label(692, y - 6, f'{value:.5f}'.replace('.', ','), 18, color, True, 'end')
        hrs, rem = divmod(round(m['predict_s']), 3600)
        mins, secs = divmod(rem, 60)
        time = f'{hrs} ч {mins} мин' if hrs else f'{mins} мин' + (f' {secs} с' if secs else '')
        label(844, y - 4, time, 17, NAVY, True, 'end')
        label(844, y - 21, 'RTX 3090' if key == 'qwen' else 'CPU', 12, MUTED, align='end')
    chart.add(Line(18, 14, 42, 14, strokeColor=col('#97623C'), strokeWidth=2, strokeDashArray=[4, 3]))
    label(49, 9, f'BM25F преподавателя: {baseline:.5f}'.replace('.', ','), 14, MUTED)
    return chart


def results(d, chart, board):
    d.start('Сколько стоит выигрыш в качестве?', 'РЕЗУЛЬТАТ   /   ТРИ ПОСЫЛКИ')
    d.text(48, 127, f'Qwen: {board["rank"]}-е место из {board["teams"]} команд. Время — для всех 63 546 кандидатов.',
           size=19, max_width=864)
    renderPDF.draw(chart, d.c, 48, H - 166 - chart.height)
    d.text(48, 450, 'Qwen работал с готовыми токенами. Оба метода на CPU читали исходные тексты.', size=16, color=MUTED)


def decision(d, data):
    d.start('Qwen точнее, CatBoost быстрее', 'ВЫВОД   /   КОД И ВЕСА')
    boost = data['methods']['boost']
    gain = boost['private_ndcg'] - data['baseline_private']
    ratio = data['methods']['qwen']['predict_s'] / boost['predict_s']
    d.gradient(48, 134, 520, 251, [NAVY, '#125C77'])
    d.text(72, 158, 'БЫСТРАЯ ПРОВЕРКА   /   CATBOOST НА CPU', size=13, color='#B0EFDF', bold=True)
    d.text(72, 199, f'{gain:+.5f} к BM25F'.replace('.', ','), size=29, color=WHITE, bold=True)
    d.text(72, 246, f'Почти в {ratio:.0f} раз быстрее Qwen', size=22, color=WHITE, bold=True, max_width=468)
    d.line(72, 307, 540, 307, color='#6E9FB7', width=1)
    d.text(72, 329, 'make predict-boost', size=22, color=WHITE, bold=True)
    d.box(589, 134, 323, 251, fill=WHITE, stroke=LINE)
    qr = QrCodeWidget(REPO, barWidth=165, barHeight=165, barBorder=4, barLevel='M')
    renderPDF.draw(Drawing(165, 165, qr), d.c, 668, H - 149 - 165)
    d.text(750, 323, 'Код, веса и команды', size=18, bold=True, color=NAVY, align='center')
    d.text(750, 354, 'GitHub  /  ir-final-project', size=15, color=TEAL, align='center')
    d.link(589, 134, 323, 251)
    d.text(48, 410, 'К вопросам:', size=15, color=MUTED, bold=True)
    for i, (x, w, label) in enumerate(((48, 133, 'А1  Метрика'), (193, 128, 'А2  Потери'), (333, 138, 'А3  Утечка'),
                                       (483, 156, 'А4  Проверка'), (651, 132, 'А5  Запуск'))):
        d.box(x, 436, w, 32, fill=ICE, radius=8)
        d.text(x + w / 2, 444, label, size=14, color=BLUE, align='center', bold=True)
        d.link(x, 434, w, 36, page=MAIN + i + 1)


def main():
    register_fonts()
    data = json.loads((HERE.parent / 'results.json').read_text(encoding='utf-8'))
    chart = quality_chart(data)
    family = 'DejaVu Sans, Arial, sans-serif'
    svg = renderSVG.SVGCanvas((chart.width, chart.height), fontHacks={
        FONTS[0]: {'family': family}, FONTS[1]: {'family': family, 'weight': 'bold'},
    })
    svg.doc.getElementsByTagName('title')[0].firstChild.nodeValue = 'Качество и время трёх посылок'
    svg.doc.getElementsByTagName('desc')[0].firstChild.nodeValue = (
        'nDCG@10 на закрытой части Kaggle и время расчёта полного теста VK MARCO на CPU или RTX 3090.'
    )
    renderSVG.draw(chart, svg, 0, 0)
    svg.save(str(HERE / 'quality-time.svg'))
    d = Deck()
    cover(d)
    evaluation(d)
    lexical(d, data['validation']['outer'])
    neural(d, data['validation']['qwen_inner_confirmation'])
    boosting(d)
    results(d, chart, data['leaderboard'])
    decision(d, data)
    appendix.build(d)
    if d.page != MAIN + RESERVE:
        raise ValueError(f'Expected {MAIN} main and {RESERVE} reserve slides, got {d.page}.')
    d.c.save()


if __name__ == '__main__':
    main()
