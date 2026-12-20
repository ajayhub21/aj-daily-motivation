#!/usr/bin/env python3
"""
AJ Daily Motivation - daily wallpaper generator.

Runs once a day (GitHub Actions, ~05:00 IST). Produces:
  output/today.jpg        2160x4680 lock screen wallpaper (what the iPhone downloads)
  output/today.json       metadata the Shortcut checks before applying (date, quote, checksum)
  output/archive/<date>.jpg  last 30 days
  history.json            every quote/design ever used, so nothing repeats

Quote source : OpenAI text model if OPENAI_API_KEY is set, else the curated bank in quotes.json
Background   : OpenAI image model if OPENAI_API_KEY is set and IMAGE_MODE != "procedural",
               else a procedural cinematic background rendered locally (free, never fails).
Text is always typeset here, never by the image model, so it is never misspelled.

Only dependencies: Pillow, numpy. Network calls use the standard library.
"""
import base64, datetime as dt, hashlib, io, json, os, random, re, sys, urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
ARCHIVE = OUT / "archive"
HISTORY = ROOT / "history.json"
QUOTES = ROOT / "quotes.json"
def _font(name):
    # repo copy first, then the Ubuntu "fonts-inter" package (installed by the workflow)
    for p in (ROOT / "fonts" / name, Path("/usr/share/fonts/opentype/inter") / name):
        if p.exists():
            return p
    raise FileNotFoundError(f"font {name} not found - install fonts-inter")


FONT_BOLD = _font("InterDisplay-SemiBold.otf")
FONT_LIGHT = _font("InterDisplay-Light.otf")

W, H = 2160, 4680
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
KEEP_ARCHIVE_DAYS = 30

# Weekly rhythm: career twice (the main goal), fitness twice, money once, mindset twice.
WEEKDAY_THEME = ["career", "fitness", "career", "money", "mindset", "fitness", "mindset"]

THEMES = {
    #           base dark tone       mid tone           metallic accent
    "career":  ((6, 9, 18),    (18, 30, 58),   (140, 175, 220)),   # navy + steel blue
    "fitness": ((8, 8, 9),     (34, 32, 31),   (196, 140, 92)),    # graphite + bronze
    "money":   ((7, 7, 10),    (30, 28, 24),   (212, 178, 106)),   # charcoal + gold
    "mindset": ((5, 6, 9),     (28, 31, 38),   (150, 178, 214)),   # black + platinum
}
DESIGNS = ["beam", "horizon", "arc", "monolith", "grid", "ridge"]


# ---------------------------------------------------------------- utilities
def log(msg):
    print(f"[generate] {msg}", flush=True)


def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def norm(q):
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


def http_json(url, payload, key, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------- quote
def valid_quote(q, used):
    words = q.replace(".", " ").split()
    return 2 <= len(words) <= 8 and norm(q) not in used and len(q) <= 48


def quote_from_llm(theme, used, key):
    model = os.environ.get("OPENAI_TEXT_MODEL", "gpt-4o-mini")
    recent = [h["quote"] for h in load_json(HISTORY, [])[-40:]]
    goals = {
        "career": "a frontend developer becoming a senior engineer: React, TypeScript, frontend architecture, AI, interviews, landing a role at a better tech company",
        "fitness": "building a strong muscular physique through consistent gym training and disciplined nutrition",
        "money": "raising income, financial discipline and financial independence",
        "mindset": "beating overthinking and procrastination, building confidence, mental toughness and consistency",
    }[theme]
    prompt = (
        f"Write ONE original motivational line for {goals}.\n"
        "Rules: 2-5 words, 6 max. Simple everyday words a 12-year-old knows. Title Case. "
        "Direct and powerful, like a command or a hard truth. No metaphors to decode. No clichés "
        "(no 'hustle', 'grind', 'believe in yourself', 'never give up', 'dream big'). "
        "No quotation marks, no author, no emoji, no explanation.\n"
        f"Must differ clearly from these recent lines: {recent}\n"
        "Reply with the line only.")
    for attempt in range(3):
        data = http_json("https://api.openai.com/v1/chat/completions",
                         {"model": model, "temperature": 1.0,
                          "messages": [{"role": "user", "content": prompt}]}, key, 40)
        q = data["choices"][0]["message"]["content"].strip().strip('"\u201c\u201d\'').strip()
        if not q.endswith((".", "!", "?")):
            q += "."
        if valid_quote(q, used):
            return q
        log(f"LLM quote rejected ({q!r}), retry {attempt + 1}")
    raise ValueError("LLM produced no valid quote")


def quote_from_bank(theme, used, rng):
    bank = load_json(QUOTES, {})
    pool = [q for q in bank.get(theme, []) if norm(q) not in used]
    if not pool:  # theme exhausted -> any unused quote from any theme
        pool = [q for t in bank.values() for q in t if norm(q) not in used]
    if not pool:
        raise RuntimeError("Quote bank exhausted - add quotes to quotes.json or set OPENAI_API_KEY")
    return rng.choice(pool)


# ---------------------------------------------------------------- backgrounds
def _grid():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    return x / W, y / H


def _col(c):
    return np.array(c, np.float32) / 255.0


def procedural_background(theme, design, rng):
    base, mid, acc = (_col(c) for c in THEMES[theme])
    x, y = _grid()
    aspect = H / W
    img = np.ones((H, W, 3), np.float32) * base

    # soft overall gradient (lighter around 40% height where the light lives)
    g = np.exp(-((y - 0.42) ** 2) / 0.09)
    img += (mid - base) * g[..., None] * 0.9
    base_img = img.copy()

    if design == "beam":
        # diagonal light shaft from the top corner
        side = rng.choice([-1, 1])
        px, py = 0.5 + side * 0.45, -0.02            # source just above a top corner
        tx, ty = 0.5 - side * 0.12, 0.58             # aims across toward lower-middle
        dx, dy = tx - px, (ty - py) * aspect
        n = np.hypot(dx, dy); dx, dy = dx / n, dy / n
        rx, ry = x - px, (y - py) * aspect
        along = rx * dx + ry * dy
        perp = np.abs(rx * dy - ry * dx)
        width = 0.03 + along * 0.08                  # widens as it travels
        fall = np.clip(along, 0, None) * np.exp(-along * 0.9)
        beam = np.exp(-(perp ** 2) / (width ** 2)) * fall
        core = np.exp(-(perp ** 2) / (0.25 * width ** 2)) * fall
        img += acc * (beam * 0.55 + core * 0.35)[..., None]
        img += acc * (np.exp(-((x - px) ** 2 + ((y - py) * aspect) ** 2) / 0.02))[..., None] * 0.25
    elif design == "horizon":
        hy = 0.46
        glow = np.exp(-((y - hy) ** 2) / 0.004) * np.exp(-((x - 0.5) ** 2) / 0.3)
        img += acc * glow[..., None] * 0.45
        img += acc * (np.exp(-((y - hy) ** 2) / 0.000015) * np.exp(-((x - 0.5) ** 2) / 0.12))[..., None] * 0.6
        img *= np.where(y > hy, 0.55 + 0.45 * np.exp(-(y - hy) * 6), 1.0)[..., None]
    elif design == "arc":
        cx, cy = 0.5 + rng.uniform(-0.25, 0.25), 0.36
        r = np.sqrt(((x - cx)) ** 2 + ((y - cy) * aspect) ** 2)
        R = rng.uniform(0.55, 0.75)
        ring = np.exp(-((r - R) ** 2) / 0.00004)
        halo = np.exp(-((r - R) ** 2) / 0.006)
        fade = np.clip(1.0 - (y - 0.15) * 1.2, 0, 1)
        img += acc * (ring * 0.7 + halo * 0.18)[..., None] * fade[..., None]
    elif design == "monolith":
        cx = 0.5
        slab = np.exp(-((x - cx) ** 2) / 0.0006) * np.clip((0.62 - y) * 3, 0, 1) * np.clip((y - 0.08) * 4, 0, 1)
        img += acc * slab[..., None] * 0.35
        refl = np.exp(-((x - cx) ** 2) / 0.002) * np.exp(-(y - 0.62) * 5) * (y > 0.62)
        img += acc * refl[..., None] * 0.12
        img += acc * (np.exp(-((y - 0.62) ** 2) / 0.00002) * np.exp(-((x - 0.5) ** 2) / 0.05))[..., None] * 0.35
    elif design == "grid":
        hz = 0.44
        below = y > hz
        depth = np.where(below, 1.0 / np.maximum(y - hz, 1e-3), 0)
        u = (x - 0.5) * depth
        v = depth
        lines = (np.exp(-((u * 1.2) % 1.0 - 0.5) ** 2 / 0.0006) + np.exp(-((v * 0.25) % 1.0 - 0.5) ** 2 / 0.0006))
        fog = np.clip((y - hz) * 3.0, 0, 1) * below
        img += acc * (lines * fog * 0.12)[..., None]
        img += acc * (np.exp(-((y - hz) ** 2) / 0.0015) * np.exp(-((x - 0.5) ** 2) / 0.2))[..., None] * 0.3
    elif design == "ridge":
        # minimal layered mountain silhouettes under a pale glow
        img += acc * (np.exp(-((x - 0.5) ** 2 + ((y - 0.30) * aspect * 0.5) ** 2) / 0.05))[..., None] * 0.16
        for i, (top, shade) in enumerate([(0.38, 0.75), (0.43, 0.55), (0.49, 0.35)]):
            phase = rng.uniform(0, 6.28)
            ridge = top + 0.025 * np.sin(x * (5 + i * 2) + phase) + 0.012 * np.sin(x * (17 + i * 5) + phase * 2)
            mask = (y > ridge)[..., None]
            layer = base * (0.6 + 0.4 * shade) + mid * 0.25 * shade
            img = np.where(mask, layer, img)
            rim = np.exp(-((y - ridge) ** 2) / 0.000004) * (0.5 - i * 0.15)
            img += acc * rim[..., None] * 0.6

    # richer light: amplify everything the design added on top of the base gradient
    img = base_img + (img - base_img) * 1.45

    # soft atmospheric bloom behind the light source area
    img += acc * (np.exp(-((x - 0.5) ** 2) / 0.18 - ((y - 0.40) ** 2) / 0.03))[..., None] * 0.05

    # floating dust / bokeh particles in the upper-middle air, never in the text zone
    dust = np.zeros((H // 4, W // 4), np.float32)
    n = 140
    px_ = rng.uniform(0, W // 4, n).astype(int)
    py_ = (rng.beta(2.2, 3.5, n) * (H // 4) * 0.62).astype(int)
    dust[np.clip(py_, 0, H // 4 - 1), np.clip(px_, 0, W // 4 - 1)] = rng.uniform(0.3, 1.0, n)
    dust_img = Image.fromarray((dust * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6))
    dust_img = dust_img.resize((W, H), Image.BICUBIC)
    d = np.asarray(dust_img).astype(np.float32) / 255
    img += acc * (d * 1.6)[..., None] * 0.35

    # vignette, dark band behind the text zone for readability
    vig = 1.0 - 0.55 * (((x - 0.5) * 1.6) ** 2 + ((y - 0.45) * 1.1) ** 2)
    img *= np.clip(vig, 0.25, 1.0)[..., None]
    band = 1.0 - 0.38 * np.exp(-((y - 0.66) ** 2) / 0.012)
    img *= band[..., None]

    # fine metallic grain: stronger in lit areas, faint in shadows, slightly tinted
    lum = img.mean(axis=2, keepdims=True)
    grain = rng.normal(0, 1, (H, W, 1)).astype(np.float32)
    img += grain * (0.006 + lum * 0.05) * (0.7 + 0.3 * acc)
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB")


def ai_background(theme, design, key):
    model = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-1")
    mood = {
        "career": "deep navy and steel-blue light, quiet modern architecture, sense of ascent",
        "fitness": "graphite and charcoal, warm bronze rim light, raw iron and concrete textures",
        "money": "black and charcoal, restrained gold highlights, polished stone and metal",
        "mindset": "near-black, cool silver light, calm stillness, vast space",
    }[theme]
    scene = {
        "beam": "a single diagonal shaft of light cutting through darkness",
        "horizon": "a distant glowing horizon line in a dark minimal landscape",
        "arc": "one thin luminous metallic arc floating in darkness",
        "monolith": "a tall slim monolith catching light on a reflective floor",
        "grid": "a dark reflective floor with faint perspective lines fading into fog",
        "ridge": "layered minimal mountain silhouettes under a pale glow",
    }[design]
    prompt = (f"Premium minimalist phone wallpaper, portrait. {scene}. {mood}. Cinematic lighting, "
              "luxury editorial aesthetic, high detail, lots of negative space, the top third mostly dark and empty, "
              "the lower-middle area calm and uncluttered. Absolutely no text, letters, numbers, logos, watermarks, "
              "people, animals, flowers or cartoons.")
    data = http_json("https://api.openai.com/v1/images/generations",
                     {"model": model, "prompt": prompt, "size": "1024x1536", "n": 1,
                      "quality": os.environ.get("OPENAI_IMAGE_QUALITY", "medium")}, key, 180)
    raw = base64.b64decode(data["data"][0]["b64_json"])
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if min(im.size) < 512:
        raise ValueError(f"image too small: {im.size}")
    # cover-fit to 2160x4680
    s = max(W / im.width, H / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    l, t = (im.width - W) // 2, (im.height - H) // 2
    im = im.crop((l, t, l + W, t + H))
    # darken text zone + top so the clock and quote stay readable
    arr = np.asarray(im).astype(np.float32) / 255
    _, y = _grid()
    shade = 1.0 - 0.45 * np.exp(-((y - 0.66) ** 2) / 0.015) - 0.25 * np.clip(0.25 - y, 0, 1) * 4
    arr *= np.clip(shade, 0.35, 1)[..., None]
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))


# ---------------------------------------------------------------- typography
def wrap(text, font, max_w, draw):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur); cur = w
    lines.append(cur)
    return lines


def highlight_count(words):
    """How many trailing words get the accent colour.
    Two-sentence quotes ("Stop Waiting. Start Becoming.") -> the second sentence.
    Otherwise the last word, or the last two when the last word is short ("Entry Fee.")."""
    for i in range(len(words) - 1, 0, -1):
        if words[i - 1].endswith((".", "!", "?")):
            n = len(words) - i
            if n <= 3:
                return n
            break
    last = words[-1].strip(".,!?")
    filler = {"and", "the", "is", "a", "an", "to", "of", "in", "for", "on", "with", "your", "you", "it"}
    if len(last) <= 4 and len(words) >= 3 and words[-2].lower().strip(",") not in filler:
        return 2
    return 1


def balanced_lines(text, font, max_w, draw, max_lines=3):
    """Split into the fewest lines that fit, choosing break points that keep lines even
    and prefer breaking right after a full stop."""
    from itertools import combinations
    words = text.split()
    n = len(words)
    for k in range(1, min(max_lines, n) + 1):
        best, best_score = None, None
        for cuts in combinations(range(1, n), k - 1):
            idx = (0,) + cuts + (n,)
            lines = [" ".join(words[idx[i]:idx[i + 1]]) for i in range(k)]
            widths = [draw.textlength(l, font=font) for l in lines]
            if max(widths) > max_w:
                continue
            score = max(widths) - min(widths)
            score -= sum(400 for c in cuts if words[c - 1].endswith((".", "!", "?")))
            score += sum(300 for c in cuts if c == n - 1)   # avoid a lone last word
            if best_score is None or score < best_score:
                best, best_score = lines, score
        if best:
            return best
    return wrap(text, font, max_w, draw)


def render_text(bg, quote, theme, date, day_no=None):
    acc = THEMES[theme][2]
    hi = tuple(min(255, int(c * 0.8 + 255 * 0.2)) for c in acc)   # accent, lifted for legibility
    white = (244, 244, 240)
    img = bg.convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    max_w = int(W * 0.80)

    # largest size that fits in <= 3 lines
    # short quotes get bigger type (up to ~300 px); long ones shrink to fit
    start_size = 300 if len(quote.split()) <= 4 else 250
    for size in range(start_size, 100, -6):
        font = ImageFont.truetype(str(FONT_BOLD), size)
        lines = balanced_lines(quote, font, max_w, d)
        if len(lines) <= 3 and all(d.textlength(l, font=font) <= max_w for l in lines):
            break
    lh = int(size * 1.12)
    block_h = lh * len(lines)
    top = int(H * 0.63) - block_h // 2   # centre of quote at 63% height (lower-middle)

    words = quote.split()
    first_hi = len(words) - highlight_count(words)
    space = d.textlength(" ", font=font)

    # accent rule above
    rule_w, rule_y = 140, top - 120
    d.rectangle([(W - rule_w) // 2, rule_y, (W + rule_w) // 2, rule_y + 6], fill=acc + (255,))

    # soft shadow pass
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    for i, line in enumerate(lines):
        lw = d.textlength(line, font=font)
        sd.text(((W - lw) / 2, top + i * lh + 8), line, font=font, fill=(0, 0, 0, 210))
    shadow = shadow.filter(ImageFilter.GaussianBlur(18))

    # words drawn one by one so the key phrase can take the accent colour
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    wi = 0
    for i, line in enumerate(lines):
        x = (W - d.textlength(line, font=font)) / 2
        for w in line.split():
            colour = hi if wi >= first_hi else white
            if wi >= first_hi:
                gd.text((x, top + i * lh), w, font=font, fill=acc + (120,))
            d.text((x, top + i * lh), w, font=font, fill=colour + (255,))
            x += d.textlength(w, font=font) + space
            wi += 1
    glow = glow.filter(ImageFilter.GaussianBlur(28))

    # small spaced label below: streak counter + theme
    small = ImageFont.truetype(str(FONT_LIGHT), 54)
    label = f"DAY {day_no}  \u00b7  {theme.upper()}" if day_no else theme.upper()
    spaced = " ".join(label)
    sw = d.textlength(spaced, font=small)
    d.text(((W - sw) / 2, top + block_h + 90), spaced, font=small, fill=acc + (210,))

    out = Image.alpha_composite(img, shadow)
    out = Image.alpha_composite(out, glow)
    out = Image.alpha_composite(out, layer)
    return out.convert("RGB")


# ---------------------------------------------------------------- main
def main():
    today = dt.datetime.now(IST).date()
    if os.environ.get("FORCE_DATE"):
        today = dt.date.fromisoformat(os.environ["FORCE_DATE"])
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    image_mode = os.environ.get("IMAGE_MODE", "ai" if key else "procedural")

    history = load_json(HISTORY, [])
    if any(h["date"] == today.isoformat() for h in history) and not os.environ.get("REGENERATE"):
        log(f"{today} already generated - nothing to do"); return 0
    history = [h for h in history if h["date"] != today.isoformat()]
    used = {norm(h["quote"]) for h in history}
    rng = random.Random(f"aj-{today.isoformat()}")

    theme = WEEKDAY_THEME[today.weekday()]
    recent_designs = [h["design"] for h in history[-3:]]
    design = rng.choice([d for d in DESIGNS if d not in recent_designs])

    quote, qsrc = None, "bank"
    if key:
        try:
            quote, qsrc = quote_from_llm(theme, used, key), "llm"
        except Exception as e:
            log(f"LLM quote failed ({e}); using bank")
    if not quote:
        quote = quote_from_bank(theme, used, rng)

    bg, bsrc = None, "procedural"
    if image_mode == "ai" and key:
        try:
            bg, bsrc = ai_background(theme, design, key), "ai"
        except Exception as e:
            log(f"AI background failed ({e}); using procedural")
    if bg is None:
        bg = procedural_background(theme, design, np.random.default_rng(rng.randrange(2**32)))

    # streak: days since the very first wallpaper (day 1 = first day of the system)
    start = dt.date.fromisoformat(history[0]["date"]) if history else today
    day_no = (today - start).days + 1
    final = render_text(bg, quote, theme, today, day_no)

    # write atomically, then verify by re-opening before publishing
    OUT.mkdir(exist_ok=True); ARCHIVE.mkdir(exist_ok=True)
    tmp = OUT / "today.tmp.jpg"
    final.save(tmp, "JPEG", quality=90, optimize=True, progressive=True)
    with Image.open(tmp) as chk:
        chk.verify()
    with Image.open(tmp) as chk:
        assert chk.size == (W, H), chk.size
    data = tmp.read_bytes()
    os.replace(tmp, OUT / "today.jpg")
    (ARCHIVE / f"{today.isoformat()}.jpg").write_bytes(data)

    meta = {"date": today.isoformat(), "quote": quote, "theme": theme, "design": design,
            "quote_source": qsrc, "background_source": bsrc, "width": W, "height": H,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "file": f"output/archive/{today.isoformat()}.jpg",
            "generated_at": dt.datetime.now(IST).isoformat(timespec="seconds")}
    (OUT / "today.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    history.append({k: meta[k] for k in ("date", "quote", "theme", "design", "quote_source", "background_source", "file")})
    HISTORY.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

    cutoff = today - dt.timedelta(days=KEEP_ARCHIVE_DAYS)
    for f in ARCHIVE.glob("*.jpg"):
        try:
            if dt.date.fromisoformat(f.stem) < cutoff:
                f.unlink()
        except ValueError:
            pass

    log(f"{today} | {theme} | {design} | {quote!r} | quote={qsrc} bg={bsrc} | {len(data)//1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
