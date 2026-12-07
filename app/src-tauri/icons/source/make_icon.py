"""Draws the app icon (icons/source/app-icon.png, 1024 px): a registration mark, as on a printer's proof,
whose circle is half solid cyan and half transparency checkerboard. Regenerate the icon set with
`npx tauri icon src-tauri/icons/source/app-icon.png` from app/."""

from pathlib import Path

from PIL import Image, ImageDraw

S = 4096  # drawn large, then scaled down for smooth edges
INK, CYAN, LIGHT, DARK = (31, 36, 48), (0, 152, 216), (236, 239, 243), (178, 186, 198)


def main() -> None:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, S - 1, S - 1), radius=int(S * 0.22), fill=INK)

    c, r = S / 2, S * 0.30  # the circle's centre and outer radius
    w = int(S * 0.045)  # line width of the ring and the crosshair
    ri = r - w * 1.6  # the quadrant disc sits inside the ring, with a dark gap

    # Inside the circle: checkerboard (transparency) top-right and bottom-left, solid cyan elsewhere.
    disc = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dd = ImageDraw.Draw(disc)
    cell = S // 20
    for y in range(0, S, cell):
        for x in range(0, S, cell):
            dd.rectangle((x, y, x + cell - 1, y + cell - 1), fill=LIGHT if (x // cell + y // cell) % 2 else DARK)
    dd.rectangle((0, 0, c, c), fill=CYAN)
    dd.rectangle((c, c, S, S), fill=CYAN)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).ellipse((c - ri, c - ri, c + ri, c + ri), fill=255)
    img.paste(disc, (0, 0), mask)

    # The registration mark: a ring and a crosshair reaching past it, set off by a dark gap.
    arm, gap = S * 0.40, w * 1.0
    d.rectangle((c - w / 2 - gap, c - ri, c + w / 2 + gap, c + ri), fill=INK)
    d.rectangle((c - ri, c - w / 2 - gap, c + ri, c + w / 2 + gap), fill=INK)
    d.ellipse((c - r, c - r, c + r, c + r), outline=CYAN, width=w)
    d.rectangle((c - w / 2, c - arm, c + w / 2, c + arm), fill=CYAN)
    d.rectangle((c - arm, c - w / 2, c + arm, c + w / 2), fill=CYAN)

    out = Path(__file__).with_name("app-icon.png")
    img.resize((1024, 1024), Image.LANCZOS).save(out)
    print(out)


if __name__ == "__main__":
    main()
