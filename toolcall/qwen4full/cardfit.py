"""PIL drawing wrapper that refuses to save text outside its declared boxes.

Checks text against its own box, the safe area, other strings and registered
obstacles. The optional 390 px copy warns when secondary type needs a phone read.
Used by render_slot_card.py; keep the score inputs in the renderer, not here.
"""
from PIL import Image, ImageDraw


class CardFitError(AssertionError):
    pass


def _inside(inner, outer, pad=0):
    px, py = pad if isinstance(pad, (tuple, list)) else (pad, pad)
    l, t, r, b = inner
    L, T, R, B = outer
    return l >= L + px and t >= T + py and r <= R - px and b <= B - py


def _overlap(a, b, gap=0):
    return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])


class FitCanvas:
    def __init__(self, w, h, bg=(255, 255, 255), safe=40, min_phone_px=6.5, hard_phone_px=5.0, phone_w=390):
        self.W, self.H, self.safe = w, h, safe
        self.min_phone_px, self.hard_phone_px, self.phone_w = min_phone_px, hard_phone_px, phone_w
        self.warnings = []
        self.im = Image.new('RGB', (w, h), bg)
        self.draw = ImageDraw.Draw(self.im)
        self.texts = []
        self.obstacles = []

    def box(self, rect, fill=None, outline=None, width=1, radius=0):
        if radius:
            self.draw.rounded_rectangle(rect, radius=radius, fill=fill, outline=outline, width=width)
        else:
            self.draw.rectangle(rect, fill=fill, outline=outline, width=width)
        return list(rect)

    def arrow(self, x0, y, x1, fill, width=8, head=26, half=18):
        self.draw.line([x0, y, x1 - head, y], fill=fill, width=width)
        self.draw.polygon([(x1 - head, y - half), (x1, y), (x1 - head, y + half)], fill=fill)
        return [x0, y - half, x1, y + half]

    def obstacle(self, bbox, label='shape'):
        self.obstacles.append((label, list(bbox)))
        return bbox

    def text(self, xy, s, font, fill, anchor='la', within=None, pad=(10, 4), **kw):
        self.draw.text(xy, s, font=font, fill=fill, anchor=anchor, **kw)
        bbox = list(self.draw.textbbox(xy, s, font=font, anchor=anchor, **kw))
        self.texts.append((s, bbox, list(within) if within else None, pad, getattr(font, 'size', 0)))
        return bbox

    def problems(self):
        out = []
        S = [self.safe, self.safe, self.W - self.safe, self.H - self.safe]
        scale = self.phone_w / self.W
        for s, bb, within, pad, size in self.texts:
            if not _inside(bb, S):
                out.append(f'"{s}" {bb} leaves the safe area {S}')
            if within and not _inside(bb, within, pad):
                out.append(f'"{s}" {bb} does not fit its box {within} with {pad} px padding')
            capx = size * scale * 0.72 if size else 99
            msg = f'"{s}" font {size} px is ~{capx:.1f} px cap height at {self.phone_w} px wide'
            if capx < self.hard_phone_px:
                out.append(msg + f' (hard floor {self.hard_phone_px})')
            elif capx < self.min_phone_px:
                self.warnings.append(msg + f' (under {self.min_phone_px}: name it in the 390 px read)')
        for i in range(len(self.texts)):
            for j in range(i + 1, len(self.texts)):
                a, b = self.texts[i], self.texts[j]
                if _overlap(a[1], b[1], gap=2):
                    out.append(f'"{a[0]}" overlaps "{b[0]}"')
        for s, bb, within, pad, _ in self.texts:
            for label, ob in self.obstacles:
                if within and ob == within:
                    continue
                if _overlap(bb, ob, gap=6):
                    out.append(f'"{s}" {bb} touches {label} {ob}')
        return out

    def save(self, path, phone=None):
        bad = self.problems()
        if bad:
            raise CardFitError('card NOT saved, %d fit problem(s):\n- ' % len(bad) + '\n- '.join(bad))
        for w in dict.fromkeys(self.warnings):
            print('cardfit WARN:', w)
        self.im.save(path)
        if phone:
            self.im.resize((self.phone_w, int(self.H * self.phone_w / self.W)), Image.LANCZOS).save(phone)
        print(f'cardfit: {len(self.texts)} strings fit-checked, 0 problems -> {path}')
        return path
