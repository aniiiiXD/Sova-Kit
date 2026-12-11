"""Build the README hero and loop diagram in docs/brand/, and one banner in each module's docs/.

Each module keeps its own banner so its README still works when the module is packaged alone.

The lettering is Fraunces and Space Grotesk, written into each SVG as outlines so
GitHub shows it without loading a font. Both fonts are under the SIL Open Font
License. Fetch them with Video Harness (`vh fetch-font <project> fraunces` and
`space-grotesk`), then run:

    python -m pip install fonttools uharfbuzz
    python docs/brand/build.py --fonts <project>/public/assets

Three colours only: ink, paper, and one yellow that marks the thing to look at.
"""
from argparse import ArgumentParser
from html import escape
from io import BytesIO
from pathlib import Path
import math

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
import uharfbuzz as hb

INK, PAPER, MARK = '#10143A', '#F6F3EC', '#FFD21F'
OUT = Path(__file__).resolve().parent
KIT = OUT.parents[1]


class Face:
    """One static cut of a font. Each glyph is defined once per file and reused."""

    def __init__(self, key, path, **axes):
        font = TTFont(path)
        if 'fvar' in font:
            font = instancer.instantiateVariableFont(font, axes)
        data = BytesIO()
        font.save(data)
        self.key = key
        self.font = TTFont(BytesIO(data.getvalue()))
        self.shaper = hb.Font(hb.Face(data.getvalue()))
        self.upem = self.font['head'].unitsPerEm
        self.glyphs = self.font.getGlyphSet()
        self.order = self.font.getGlyphOrder()

    def outline(self, glyph):
        pen = SVGPathPen(self.glyphs, ntos=lambda value: str(round(value)))
        self.glyphs[self.order[glyph]].draw(TransformPen(pen, (1, 0, 0, -1, 0, 0)))
        return pen.getCommands()

    def shape(self, text, size, tracking):
        buffer = hb.Buffer()
        buffer.add_str(text)
        buffer.guess_segment_properties()
        hb.shape(self.shaper, buffer, {'kern': True, 'liga': True})
        scale, x, placed = size / self.upem, 0.0, []
        for info, position in zip(buffer.glyph_infos, buffer.glyph_positions):
            placed.append((info.codepoint, x + position.x_offset * scale, -position.y_offset * scale))
            x += position.x_advance * scale + tracking * size
        return placed, x - tracking * size, scale


class Drawing:
    def __init__(self, width, height, title, description, background, radius=28):
        self.width, self.height, self.title, self.description = width, height, title, description
        self.body, self.used, self.style = [], {}, ''
        edge = '' if background == INK else f' stroke="{INK}" stroke-opacity=".14" stroke-width="2"'
        self.add(f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="{radius}" fill="{background}"{edge}/>')

    def add(self, markup):
        self.body.append(markup)

    def text(self, face, content, x, y, size, fill=INK, anchor='start', opacity=1, tracking=0.0):
        placed, width, scale = face.shape(content, size, tracking)
        x -= {'start': 0, 'middle': width / 2, 'end': width}[anchor]
        uses = []
        for glyph, dx, dy in placed:
            name = f'{face.key}{glyph}'
            if name not in self.used:
                self.used[name] = face.outline(glyph)
            if self.used[name]:
                uses.append(f'<use href="#{name}" transform="translate({x + dx:.1f} {y + dy:.1f}) scale({scale:.5f})"/>')
        alpha = '' if opacity == 1 else f' fill-opacity="{opacity}"'
        self.add(f'<g fill="{fill}"{alpha}>{"".join(uses)}</g>')
        return width

    def write(self, name):
        glyphs = ''.join(f'<path id="{key}" d="{path}"/>' for key, path in self.used.items())
        style = f'<style>{self.style}</style>' if self.style else ''
        target = KIT / name
        target.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}" role="img" aria-labelledby="t d">'
            f'<title id="t">{escape(self.title)}</title><desc id="d">{escape(self.description)}</desc>'
            f'{style}<defs>{glyphs}</defs>{"".join(self.body)}</svg>\n', encoding='utf-8')
        print(f'{target.stat().st_size:>7}  {name}')


def circle(x, y, r, fill, stroke=None, width=4):
    edge = f' stroke="{stroke}" stroke-width="{width}"' if stroke else ''
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}"{edge}/>'


def diamond(x, y, r, fill=MARK):
    return (f'<rect x="{x - r}" y="{y - r}" width="{2 * r}" height="{2 * r}" fill="{fill}" stroke="{INK}" '
            f'stroke-width="4" transform="rotate(45 {x} {y})"/>')


def line(x1, y1, x2, y2, width=4, colour=INK, extra=''):
    return f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{colour}" stroke-width="{width}" fill="none"{extra}/>'


def hero(display, body):
    art = Drawing(1600, 540, 'Sova-Kit', 'Two yellow owl eyes above the Sova-Kit wordmark and the line: '
                  'From recorded agent work to a change you can verify and ship.', INK)
    art.style = ('.eye{transform-box:fill-box;transform-origin:center;animation:blink 7s infinite}'
                 '@keyframes blink{0%,45%,51%,100%{transform:scaleY(1)}48%{transform:scaleY(.08)}}'
                 '@media (prefers-reduced-motion:reduce){.eye{animation:none}}')
    for x in (690, 910):
        art.add(f'<g class="eye">{circle(x, 152, 82, MARK)}{circle(x + 5, 155, 34, INK)}{circle(x + 17, 143, 9, PAPER)}</g>')
    art.text(display, 'Sova-Kit', 800, 398, 190, PAPER, 'middle', tracking=-.022)
    art.text(body[500], 'From recorded agent work to a change you can verify and ship.', 800, 474, 36, PAPER, 'middle', .86)
    art.write('docs/brand/hero.svg')


def loop(display, body):
    art = Drawing(1600, 630, 'The Sova-Kit loop',
                  'A run is traced by SwitchIt. SwitchUp proposes one change from a reviewed correction, replays the '
                  'active and proposed versions on the same pinned cases, and you activate it. The next run carries '
                  'the new version.', PAPER)
    xs, y = [190, 495, 800, 1105, 1410], 262
    stations = [('Run', ['Your agent does', 'real work.']),
                ('Trace', ['Each step is kept', 'with its outcome.']),
                ('Change', ['One fix, from a', 'reviewed correction.']),
                ('Replay', ['Old and new, on the', 'same pinned cases.']),
                ('Activate', ['You switch it on,', 'and can roll back.'])]
    for label, left, right in (('SwitchIt', xs[0], xs[1]), ('SwitchUp', xs[2], xs[4])):
        art.add(f'<path d="M{left - 70} 164V150H{right + 70}V164" stroke="{INK}" stroke-width="2" fill="none" stroke-opacity=".5"/>')
        art.text(body[600], label, (left + right) / 2, 122, 34, anchor='middle')
    art.add(line(xs[0], y, xs[-1], y))
    for x in xs[1:]:
        art.add(f'<path d="M{x - 62} {y - 11}L{x - 44} {y}L{x - 62} {y + 11}Z" fill="{INK}"/>')
    art.add(f'<rect x="{xs[0] - 22}" y="{y - 22}" width="44" height="44" fill="{INK}"/>')
    art.add(circle(xs[1], y, 26, PAPER, INK))
    art.add(circle(xs[2], y, 26, PAPER, INK))
    art.add(diamond(xs[3], y, 24))
    art.add(circle(xs[4], y, 26, INK))
    for x, (name, lines) in zip(xs, stations):
        art.text(display, name, x, 360, 58, anchor='middle', tracking=-.015)
        for row, words in enumerate(lines):
            art.text(body[400], words, x, 404 + row * 34, 26, anchor='middle', opacity=.82)
    art.add(f'<path d="M{xs[4]} 476V548H{xs[0]}V494" stroke="{INK}" stroke-width="3" fill="none" stroke-dasharray="10 9"/>')
    art.add(f'<path d="M{xs[0] - 11} 496L{xs[0]} 476L{xs[0] + 11} 496Z" fill="{INK}"/>')
    note = 'The next run carries the new version'
    width = body[500].shape(note, 28, 0)[1]
    art.add(f'<rect x="{800 - width / 2 - 22}" y="526" width="{width + 44}" height="44" fill="{PAPER}"/>')
    art.text(body[500], note, 800, 558, 28, anchor='middle')
    art.write('docs/brand/loop.svg')


def trajectory_mark(art):
    for y, steps, end in ((96, 6, INK), (150, 4, MARK), (204, 7, PAPER)):
        last = 1040 + (steps + 1) * 58
        art.add(line(1048, y, last, y, 3))
        art.add(f'<rect x="1040" y="{y - 9}" width="18" height="18" fill="{INK}"/>')
        for step in range(1, steps + 1):
            art.add(circle(1040 + step * 58, y, 7, PAPER, INK, 3))
        art.add(circle(last, y, 15, end, INK, 5 if end == MARK else 3))


def gate_mark(art):
    art.add(line(1070, 150, 1500, 150))
    art.add(circle(1070, 150, 28, PAPER, INK))
    art.add(diamond(1285, 150, 26))
    art.add(circle(1500, 150, 28, INK))


def frames_mark(art):
    for index in range(5):
        x = 1040 + index * 98
        art.add(f'<rect x="{x}" y="88" width="80" height="104" fill="{MARK if index == 2 else PAPER}" stroke="{INK}" stroke-width="3"/>')
    art.add(line(1040, 226, 1512, 226, 3))
    art.add(f'<path d="M{1040 + 2 * 98 + 28} 226L{1040 + 2 * 98 + 40} 206L{1040 + 2 * 98 + 52} 226Z" fill="{INK}"/>')


def tokens_mark(art):
    for index in range(24):
        height = 44 + 62 * abs(math.sin(index * 1.7 + .6))
        reused = index < 17
        art.add(f'<rect x="{1040 + index * 20}" y="{208 - height:.0f}" width="12" height="{height:.0f}" '
                f'fill="{MARK if reused else INK}" stroke="{INK}" stroke-width="2"/>')


def banner(display, body, name, title, sentence, mark):
    art = Drawing(1600, 300, title, sentence, PAPER, radius=24)
    art.text(display, title, 84, 158, 112, tracking=-.022)
    art.text(body[400], sentence, 88, 226, 34, opacity=.86)
    mark(art)
    art.write(name)


def main():
    parser = ArgumentParser(description='Build the README hero, loop diagram and module banners.')
    parser.add_argument('--fonts', type=Path, required=True, help='Folder holding fraunces.ttf and space-grotesk.ttf')
    fonts = parser.parse_args().fonts
    display = Face('d', fonts / 'fraunces.ttf', opsz=144, wght=540, SOFT=0, WONK=1)
    body = {weight: Face(f'b{weight}', fonts / 'space-grotesk.ttf', wght=weight) for weight in (400, 500, 600)}
    hero(display, body)
    # Small serif needs the sturdier low optical size, or its hairlines vanish.
    loop(Face('s', fonts / 'fraunces.ttf', opsz=36, wght=560, SOFT=0, WONK=1), body)
    banner(display, body, 'SwitchIt/docs/banner.svg', 'SwitchIt', 'Follow an agent run from the request to its outcome.', trajectory_mark)
    banner(display, body, 'SwitchUp/docs/banner.svg', 'SwitchUp', 'Replay a change on the same cases before it ships.', gate_mark)
    banner(display, body, 'video-harness/docs/banner.svg', 'Video Harness', 'Editable product films, built with your agent.', frames_mark)
    banner(display, body, 'optimization/sova-cache-handoff/docs/banner.svg', 'Cache Handoff', 'Reuse the context your workers share.', tokens_mark)


if __name__ == '__main__':
    main()
