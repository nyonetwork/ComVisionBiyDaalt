"""Builds HRNet_Biy_Daalt.pptx (Mongolian) from biydaalt/results. Run analyze_model.py first."""
import json
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
ROOT = os.path.abspath(os.path.join(HERE, '..'))
M = json.load(open(os.path.join(RES, 'metrics.json')))

NAVY, BLUE, ORANGE = RGBColor(0x12, 0x23, 0x3F), RGBColor(0x1F, 0x6F, 0xB4), RGBColor(0xE0, 0x7A, 0x1F)
INK, MUTED, LIGHT, WHITE = RGBColor(0x1B, 0x1F, 0x2A), RGBColor(0x5A, 0x63, 0x70), RGBColor(0xEE, 0xF3, 0xF8), RGBColor(255, 255, 255)
FONT = 'Calibri'

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SECTIONS = ['Асуудал', 'Өгөгдөл', 'Аргачлал', 'Үр дүн', 'Дүгнэлт']


def bg(slide, color):
    f = slide.background.fill
    f.solid(); f.fore_color.rgb = color


def text(slide, x, y, w, h, s, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    lines = s if isinstance(s, list) else [s]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = ln
        r.font.size, r.font.bold, r.font.italic, r.font.name = Pt(size), bold, italic, FONT
        r.font.color.rgb = color
        if i: p.space_before = Pt(8)
    return tb


def box(slide, x, y, w, h, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill; s.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.06
    s.shadow.inherit = False
    return s


def content_slide(section, title, notes=''):
    s = prs.slides.add_slide(BLANK); bg(s, WHITE)
    text(s, 0.6, 0.38, 8, 0.3, section.upper(), 12, True, ORANGE)
    text(s, 0.6, 0.7, 12.1, 0.9, title, 32, True, NAVY)
    text(s, 12.2, 7.0, 0.6, 0.3, str(len(prs.slides)), 11, False, MUTED, PP_ALIGN.RIGHT)
    text(s, 0.6, 7.0, 8, 0.3, 'HRNet · Human Pose Estimation', 11, False, MUTED)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def bullets(slide, x, y, w, items, size=18, gap=14):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(4.5))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if i: p.space_before = Pt(gap)
        if isinstance(it, tuple):
            r = p.add_run(); r.text = it[0] + ' '; r.font.bold = True; r.font.color.rgb = BLUE
            r.font.size, r.font.name = Pt(size), FONT
            r = p.add_run(); r.text = it[1]; r.font.color.rgb = INK
        else:
            r = p.add_run(); r.text = it; r.font.color.rgb = INK
        r.font.size, r.font.name = Pt(size), FONT


def card(slide, x, y, w, h, head, body, num=None, size=15):
    box(slide, x, y, w, h)
    if num:
        c = box(slide, x + 0.25, y + 0.25, 0.5, 0.5, BLUE, MSO_SHAPE.OVAL)
        tf = c.text_frame; tf.margin_left = tf.margin_right = 0
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = str(num); r.font.size = Pt(16); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = FONT
        text(slide, x + 0.95, y + 0.27, w - 1.15, 0.5, head, 18, True, NAVY, anchor=MSO_ANCHOR.MIDDLE)
        text(slide, x + 0.3, y + 0.95, w - 0.6, h - 1.05, body, size, False, INK)
    else:
        text(slide, x + 0.3, y + 0.25, w - 0.6, 0.5, head, 18, True, NAVY)
        text(slide, x + 0.3, y + 0.85, w - 0.6, h - 1.0, body, size, False, INK)


def table(slide, x, y, w, rows, colw, hl_rows=(), size=14, rh=0.42):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rh * len(rows))).table
    for j, cw in enumerate(colw):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rh)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = str(v); c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (RGBColor(0xDD, 0xEB, 0xF7) if i in hl_rows else (WHITE if i % 2 else LIGHT))
            p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            for r in p.runs:
                r.font.size, r.font.name = Pt(size), FONT
                r.font.bold = (i == 0) or (i in hl_rows)
                r.font.color.rgb = WHITE if i == 0 else INK


def pic(slide, name, x, y, w=None, h=None):
    kw = {}
    if w: kw['width'] = Inches(w)
    if h: kw['height'] = Inches(h)
    return slide.shapes.add_picture(os.path.join(RES, name), Inches(x), Inches(y), **kw)


# ---------------------------------------------------------------- 1. Title
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
text(s, 0.9, 2.0, 11.5, 0.4, 'БИЕ ДААЛТ  ·  КОМПЬЮТЕР ХАРАА', 14, True, ORANGE)
text(s, 0.9, 2.6, 11.5, 1.6, 'HRNet: хүний биеийн позыг өндөр нягтралтайгаар илрүүлэх', 44, True, WHITE)
text(s, 0.9, 4.5, 11.5, 0.5, 'Deep High-Resolution Representation Learning for Human Pose Estimation (CVPR 2019)', 18, False, RGBColor(0xB8, 0xC7, 0xDB), italic=True)
text(s, 0.9, 6.3, 11.5, 0.4, 'Гүйцэтгэсэн: ______________   ·   Удирдсан багш: ______________', 14, False, RGBColor(0xB8, 0xC7, 0xDB))

# ---------------------------------------------------------------- 2. Structure
s = content_slide('Агуулга', 'Слайдын бүтэц')
for i, (n, d) in enumerate(zip(SECTIONS, ['Pose estimation гэж юу вэ, ямар бэрхшээлтэй вэ', 'COCO ба MPII датасет, үнэлгээний хэмжүүр',
                                           'HRNet-ийн архитектур, heatmap, хэрэгжүүлэлт', 'Нарийвчлал, хэмжээ, хурд — харьцуулалт', 'Гол дүгнэлт, хязгаарлалт']), ):
    y = 1.9 + i * 0.98
    c = box(s, 0.9, y, 0.7, 0.7, BLUE if i != 3 else ORANGE, MSO_SHAPE.OVAL)
    p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(i + 1); r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = FONT
    text(s, 1.9, y + 0.02, 4, 0.7, f'{n}', 26, True, NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 5.2, y + 0.02, 7.5, 0.7, d, 18, False, MUTED, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 3. Problem
s = content_slide('1 · Асуудал', 'Зургаас хүний үе мөч, гол цэгүүдийг олох')
bullets(s, 0.6, 1.9, 6.2, [
    ('Даалгавар:', 'зураг дээрх хүн бүрийн үе мөчийн (нүд, мөр, тохой, бэлхүүс, өвдөг…) байрлалыг (x, y) координатаар таах.'),
    ('Хэрэглээ:', 'спортын шинжилгээ, эрүүл мэнд/эргономик, AR/VR, хүн-машины харилцаа, хяналтын камер, үйлдэл таних.'),
    ('Бэрхшээл:', 'бие бие нэгнээ халхлах, хувцас, өөр өнцөг, жижиг хүн, олон хүн.'),
], 17, 18)
card(s, 7.3, 1.9, 5.4, 2.3, 'Өмнөх аргын сул тал',
     'Сүлжээ зургийг өндөр → нам нягтралд шахаад дараа нь буцааж сэргээдэг (ResNet + deconv). Орон зайн нарийн мэдээлэл алдагддаг.')
card(s, 7.3, 4.45, 5.4, 2.3, 'HRNet-ийн санаа',
     'Өндөр нягтралтай салаагаа бүх сүлжээний туршид хадгалж, нам нягтралтай салаануудтай зэрэгцээ ажиллуулан давтан холино.')

# ---------------------------------------------------------------- 4. Dataset
s = content_slide('2 · Өгөгдөл', 'COCO Keypoints ба MPII Human Pose')
rows = [['', 'COCO', 'MPII'],
        ['Зураг (train / val)', '≈57K / 5K (2017)', '≈25K нийт'],
        ['Хүний тоо', '≈150K train дээр', '≈40K'],
        ['Keypoint тоо', '17', '16'],
        ['Үнэлгээ', 'OKS дээр суурилсан AP', 'PCKh@0.5'],
        ['Оролтын хэмжээ', '256×192, 384×288', '256×256'],
        ['Config (repo)', 'experiments/coco/', 'experiments/mpii/']]
table(s, 0.6, 1.9, 7.4, rows, [2.4, 2.7, 2.3], size=14, rh=0.55)
card(s, 8.4, 1.9, 4.3, 3.0, 'COCO 17 цэг',
     ['Нүүр: хамар, 2 нүд, 2 чих', 'Их бие: 2 мөр, 2 тохой, 2 бугуй', 'Хөл: 2 хип, 2 өвдөг, 2 шагай'])
text(s, 8.4, 5.2, 4.3, 1.6, 'Ашигласан тоон мэдээлэл нь HRNet-ийн албан ёсны repo болон нийтлэлээс авсан. Датасетийг өөрөө татаагүй тул таамаглалыг дахин сургаагүй (Үр дүн хэсгийг үзнэ үү).',
     13, False, MUTED, italic=True)

# ---------------------------------------------------------------- 5. Method 1
s = content_slide('3 · Аргачлал', 'Зэрэгцээ олон нягтралтай салаа')
pic(s, 'branches.png', 0.6, 1.75, w=8.2)
bullets(s, 9.1, 1.9, 3.7, [
    ('Stem + Stage 1:', 'зургийг 1/4 болгоно.'),
    ('Stage 2→4:', 'шинэ салаа бүр өмнөхөөсөө 2 дахин бага нягтралтай, 2 дахин олон channel-тай.'),
    ('Өндөр нягтралтай салаа', 'эцэс хүртэл хадгалагдана → heatmap гаргана.'),
], 16, 14)
text(s, 0.6, 5.7, 8.2, 1.0, 'W32 хувилбар: C = 32, 64, 128, 256. W48 хувилбар: C = 48, 96, 192, 384. Модулийн тоо stage бүрт 1 / 4 / 3.', 14, False, MUTED)

# ---------------------------------------------------------------- 6. Method 2
s = content_slide('3 · Аргачлал', 'Fusion, heatmap, төгсгөл хүртэлх шугам хоолой')
card(s, 0.6, 1.9, 3.9, 2.4, 'Exchange unit',
     'Салаа бүр бусад салаанаас мэдээлэл авна: өндөр нягтралаас нам рүү strided conv, нам-аас өндөр рүү 1×1 conv + upsample. Дараа нь нийлбэр (SUM).', 1)
card(s, 4.7, 1.9, 3.9, 2.4, 'Heatmap регресс',
     'Эцсийн 1×1 conv нь keypoint бүрт нэг heatmap (64×48) гаргана. Зорилтот: Gaussian (σ = 2), loss: MSE.', 2)
card(s, 8.8, 1.9, 3.9, 2.4, 'Декод хийх',
     'argmax цэг + ¼ pixel шилжилт, дараа нь affine хувиргалтаар анхны зураг руу буцаана. Flip test: эргүүлсэн зургийн heatmap-тай дундажлана.', 3)
steps = ['Зураг', 'Хүн илрүүлэгч\n(bbox)', 'Crop 256×192', 'HRNet', 'Heatmap ×17', 'Координат']
for i, st in enumerate(steps):
    x = 0.6 + i * 2.05
    b = box(s, x, 5.0, 1.85, 1.1, NAVY if i == 3 else BLUE)
    tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for k, ln in enumerate(st.split('\n')):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = ln; r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = FONT
    if i < 5:
        text(s, x + 1.82, 5.25, 0.25, 0.5, '›', 24, True, ORANGE, PP_ALIGN.CENTER)
text(s, 0.6, 6.3, 12, 0.4, 'HRNet нь нэг хүнд зориулсан → олон хүнтэй зураг дээр эхлээд top-down аргаар хүн бүрийн bbox олно.', 14, False, MUTED)

# ---------------------------------------------------------------- 7. Method 3 (our code)
s = content_slide('3 · Аргачлал', 'Хэрэгжүүлэлт: ажиллах код')
card(s, 0.6, 1.9, 6.0, 4.7, 'biydaalt/hrnet_demo.py',
     ['• Repo-ийн pose_hrnet.py загварыг ашиглана', '• Зураг, видео, вебкамер дэмжинэ',
      '• Хүн илрүүлэлт: full / rcnn (Faster R-CNN) / --bbox', '• Flip test, ¼ pixel post-process (repo-той адил)',
      '• Араг яс зурж, keypoint бүрийн итгэлцэл хэвлэнэ', '• Жин (weights) ачаалах --weights'], size=17)
card(s, 6.9, 1.9, 5.8, 2.3, 'biydaalt/analyze_model.py',
     'Параметр, GFLOPs, хоцрогдол хэмжиж, график зурна (үр дүнгийн слайдууд эндээс).')
box(s, 6.9, 4.45, 5.8, 2.15, NAVY)
text(s, 7.15, 4.65, 5.3, 1.8, ['python biydaalt/hrnet_demo.py \\', '  --input person.jpg --detector rcnn \\',
                                '  --weights models/pytorch/pose_coco/\\', '  pose_hrnet_w32_256x192.pth'], 13, False, WHITE)

# ---------------------------------------------------------------- 8. Results: accuracy
s = content_slide('4 · Үр дүн', 'COCO val2017: HRNet нь бага параметрээр өндөр нарийвчлалтай')
rows = [['Загвар', 'Оролт', 'Параметр', 'GFLOPs', 'AP', 'AR']]
for a, b, c, d, e, f in [('ResNet-50', '256×192', '34.0M', 8.9, .704, .763), ('ResNet-152', '256×192', '68.6M', 15.7, .720, .778),
                         ('ResNet-152', '384×288', '68.6M', 35.3, .743, .797), ('HRNet-W32', '256×192', '28.5M', 7.1, .744, .798),
                         ('HRNet-W32', '384×288', '28.5M', 16.0, .758, .809), ('HRNet-W48', '384×288', '63.6M', 32.9, .763, .812)]:
    rows.append([a, b, c, d, f'{e:.3f}', f'{f:.3f}'])
table(s, 0.6, 1.9, 8.0, rows, [1.9, 1.3, 1.3, 1.1, 1.2, 1.2], hl_rows=(4, 5, 6), size=15, rh=0.58)
text(s, 0.6, 6.15, 8, 0.6, 'Эх сурвалж: HRNet repo README (flip test, person AP 56.4 detector).', 12, False, MUTED, italic=True)
for k, (big, lab) in enumerate([('+4.0', 'AP: HRNet-W32 vs ResNet-50\n(256×192)'), ('−16%', 'параметр: 28.5M vs 34.0M'), ('−20%', 'GFLOPs: 7.1 vs 8.9')]):
    y = 1.9 + k * 1.65
    box(s, 9.0, y, 3.7, 1.45)
    text(s, 9.25, y + 0.15, 3.3, 0.7, big, 38, True, ORANGE if k == 0 else BLUE)
    text(s, 9.25, y + 0.88, 3.3, 0.55, lab.split('\n'), 12, False, MUTED)

# ---------------------------------------------------------------- 8b. Results: our demo
s = content_slide('4 · Үр дүн', 'Бидний демо: бодит зураг дээрх үр дүн')
pic(s, 'bus_pose.jpg', 0.6, 1.75, h=5.0)
bullets(s, 5.2, 1.9, 7.5, [
    ('Загвар:', 'HRNet-W32, 256×192, албан ёсны COCO pretrained жин.'),
    ('Хүн илрүүлэгч:', 'Faster R-CNN (MobileNetV3) → 4 хүн олсон (зургийн бодит тоотой тэнцүү).'),
    ('Харагдсан зүйл:', 'нүүр, мөр, тохой, хип, өвдөг, шагай зөв байрласан; зураг хаагдсан (баруун талын хүн) болон хагас харагдсан (зүүн талын хүн) тохиолдолд ч араг яс үргэлжилсэн.'),
    ('Өнгө:', 'цэнхэр — баруун тал, улбар шар — зүүн тал, ногоон — их бие/нүүр.'),
    ('Хурд:', '4 хүн, flip test-тэй, CPU дээр ≈ 1.8 сек.'),
], 16, 14)
text(s, 5.2, 6.35, 7.5, 0.5, 'Чанарын (qualitative) жишээ; AP-г өөрөө тооцоогүй. Зураг: нийтийн жишиг зураг (bus.jpg).', 12, False, MUTED, italic=True)

# ---------------------------------------------------------------- 9. Results: cost
s = content_slide('4 · Үр дүн', 'Нарийвчлал ба хэмжээ / тооцооны зардал')
pic(s, 'acc_vs_cost.png', 0.6, 1.8, w=8.3)
r = {x['name'].split()[0]: x for x in M['rows'] if '256' in x['name']}
bullets(s, 9.2, 1.9, 3.6, [
    ('Бидний шалгалт:', 'repo-ийн config-оос загвар бүтээж параметр тоолоход README-тэй таарсан (34.0M, 68.6M, 28.5M, 63.6M).'),
    ('График:', 'HRNet (цэнхэр) ижил зардалд илүү өндөр AP-тай.'),
], 15, 14)

box(s, 0.6, 5.35, 8.3, 1.2, RGBColor(0xDD, 0xEB, 0xF7))
text(s, 0.85, 5.5, 7.8, 0.9, ['HRNet-W32 (28.5M параметр, 7.1 GFLOPs) нь ResNet-152-оос (68.6M, 15.7 GFLOPs)', 'илүү өндөр AP-тай: 74.4 vs 72.0.'], 17, True, NAVY)

# ---------------------------------------------------------------- 10. Results: latency
s = content_slide('4 · Үр дүн', 'Хурд: бидний хэмжилт')
pic(s, 'latency.png', 0.6, 1.8, w=7.6)
rows_ = M['rows']
rows = [['Загвар', 'Парам.', 'Хоцрогдол']] + [[x['name'].replace('  ', ' '), f"{x['params_M']}M", f"{x['latency_ms']} ms"] for x in rows_]
table(s, 8.5, 1.9, 4.3, rows, [2.2, 0.9, 1.2], hl_rows=(3, 4, 5), size=12, rh=0.5)
text(s, 8.5, 5.1, 4.3, 1.6, [f"Төхөөрөмж: {M['device']}, batch = 1, санамсаргүй жин.",
                             'HRNet нь FLOPs-д ижил ч олон салаа, жижиг conv-ийн улмаас бодит хугацаанд ResNet-50-аас удаан.'], 13, False, MUTED)

# ---------------------------------------------------------------- 11. Conclusion
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
text(s, 0.9, 0.7, 11, 0.9, 'Дүгнэлт', 40, True, WHITE)
items = [('Нарийвчлал', 'HRNet-W32 нь ResNet-50-аас 4 AP өндөр, ResNet-152-оос ч 2.4 AP өндөр бөгөөд бага параметртэй.'),
         ('Шалтгаан', 'Өндөр нягтралыг төгсгөл хүртэл хадгалж, олон нягтралтай салаануудыг давтан холих нь орон зайн нарийн мэдээллийг алдагдуулахгүй.'),
         ('Хязгаарлалт', 'Хүн илрүүлэгч шаардана; олон салаа тул CPU/бага GPU дээр хоцрогдол өндөр (манай CPU хэмжилтээр ~' + str(round(r['HRNet-W32']['latency_ms'])) + ' ms/хүн).'),
         ('Цаашид', 'Өөрийн видео/вебкамер дээр бодит цагт туршиж, бага хэмжээний загвар (lite) эсвэл өөрийн өгөгдлөөр fine-tune хийх.')]
for i, (h, b) in enumerate(items):
    y = 1.9 + i * 1.25
    text(s, 0.9, y, 2.6, 0.6, h, 22, True, ORANGE)
    text(s, 3.6, y, 8.8, 1.1, b, 18, False, WHITE)

out = os.path.join(HERE, 'HRNet_Biy_Daalt.pptx')
prs.save(out)
print('saved', out)
